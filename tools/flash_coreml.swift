// Local fixed-shape measurements. Synthetic en and authorized zh/nan packages are distinct.
// A preferred device in a compute plan is not a hardware execution trace.
import CoreML
import CryptoKit
import Foundation

struct Invalid: Error, CustomStringConvertible {
    let description: String
    init(_ why: String) { description = why }
}

func emit(_ object: [String: Any]) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
}

func ms(_ start: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
}

func digest(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

func deviceName(_ device: MLComputeDevice) -> String {
    switch device {
    case .cpu: return "cpu"
    case .gpu: return "gpu"
    case .neuralEngine: return "ane"
    @unknown default: return "unknown"
    }
}

func describe(_ plan: MLComputePlan) throws -> [String: [String: Int]] {
    guard case .program(let program) = plan.modelStructure,
          let main = program.functions["main"] else { throw Invalid("missing main") }
    var counts: [String: [String: Int]] = [:]
    func visit(_ block: MLModelStructure.Program.Block) {
        for op in block.operations {
            let preferred = plan.deviceUsage(for: op).map { deviceName($0.preferred) } ?? "unknown"
            counts[preferred, default: [:]][op.operatorName, default: 0] += 1
            op.blocks.forEach(visit)
        }
    }
    visit(main.block)
    return counts
}

func compare(_ values: [Float], _ reference: [Float]) throws -> [String: Any] {
    var maximum = 0.0, squared = 0.0
    var differences = [[String: Any]]()
    var ids = [UInt32]()
    guard values.count == reference.count, values.count.isMultiple(of: 8192) else { throw Invalid("logit shape") }
    for row in 0..<(values.count / 8192) {
        let start = row * 8192
        var expected = start, actual = start
        for j in start..<(start + 8192) {
            let x = values[j], y = reference[j]
            guard x.isFinite && y.isFinite else { throw Invalid("non-finite output") }
            if x > values[actual] { actual = j }
            if y > reference[expected] { expected = j }
            let d = Double(x) - Double(y)
            squared += d * d
            maximum = max(maximum, abs(d))
        }
        ids.append(UInt32(actual - start))
        if expected != actual {
            differences.append(["frame": row, "expected": expected - start, "actual": actual - start,
                                "reference_gap": reference[expected] - reference[actual]])
        }
    }
    return ["max_abs": maximum, "rmse": sqrt(squared / Double(values.count)),
            "wrong_ids": differences.count, "differences": differences,
            "frame_sha256": digest(ids.withUnsafeBytes { Data($0) })]
}

func predict(_ model: MLModel, _ mel: Data) throws -> ([Float], Double, Double) {
    let start = DispatchTime.now().uptimeNanoseconds
    let frames = mel.count / (128 * 4)
    guard [127, 255].contains(frames), mel.count == frames * 128 * 4 else { throw Invalid("mel length") }
    let input = try MLMultiArray(shape: [1, NSNumber(value: frames), 128], dataType: .float32)
    guard input.strides.suffix(2) == [128,1] else { throw Invalid("input strides") }
    mel.copyBytes(to: input.dataPointer.assumingMemoryBound(to: UInt8.self), count: mel.count)
    let features = try MLDictionaryFeatureProvider(dictionary: ["mel": input])
    let t = DispatchTime.now().uptimeNanoseconds
    let prediction = try model.prediction(from: features)
    let predictMS = ms(t)
    guard let result = prediction.featureValue(for: "logits")?.multiArrayValue,
          result.shape == [1, NSNumber(value: (frames + 1) / 2), 8192], result.dataType == .float32,
          result.strides.suffix(2) == [8192,1] else { throw Invalid("output shape or strides") }
    let logits = Array(UnsafeBufferPointer(start: result.dataPointer.assumingMemoryBound(to: Float.self),
                                           count: result.count))
    return (logits, predictMS, ms(start))
}

struct Release: Decodable {
    struct Entry: Decodable {
        struct Tensor: Decodable { let sha256: String }
        let name: String
        let language: String
        let samples: Int
        let mel: Tensor
        let logits: Tensor
    }
    let kind: String
    let model_sha256: String
    let fixed: [Entry]
}

func loadCase(_ dir: URL, _ entry: Release.Entry?) throws -> (Data, Data, [Float]) {
    let mel = try Data(contentsOf: dir.appendingPathComponent(entry.map { $0.name + ".mel" } ?? "mel-20480.f32le"))
    let logits = try Data(contentsOf: dir.appendingPathComponent(entry.map { $0.name + ".logits" } ?? "logits-en-20480.f32le"))
    let rows = entry == nil ? 64 : 128
    guard mel.count == (2*rows-1)*128*4, logits.count == rows*8192*4 else { throw Invalid("fixture length") }
    if let entry {
        guard entry.samples == 40960, digest(mel) == entry.mel.sha256, digest(logits) == entry.logits.sha256
        else { throw Invalid("fixed input or reference mismatch") }
    }
    return (mel, logits, logits.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) })
}

func run(_ dir: URL, _ precision: String, language: String?, only: String?) async throws {
    var entries = [Release.Entry]()
    var stateDigest: String?
    if let language {
        let data = try Data(contentsOf: dir.appendingPathComponent("reference.json"))
        let release = try JSONDecoder().decode(Release.self, from: data)
        entries = release.fixed.filter { $0.language == language }
        guard release.kind == "official-fp32", entries.count == (language == "zh" ? 20 : 10)
        else { throw Invalid("incomplete release reference") }
        stateDigest = release.model_sha256
    }
    let (mel, logits, reference) = try loadCase(dir, entries.first)
    let stem = language.map { "release-" + $0 } ?? "encoder"
    let package = dir.appendingPathComponent("\(stem)-\(precision).mlpackage")
    let t = DispatchTime.now().uptimeNanoseconds
    let compiled = try await MLModel.compileModel(at: package)
    defer { try? FileManager.default.removeItem(at: compiled) }
    let compileMS = ms(t)
    let configurations: [(String, MLComputeUnits)] = [
        ("cpuOnly", .cpuOnly), ("cpuAndNeuralEngine", .cpuAndNeuralEngine), ("all", .all)
    ]
    let policies = configurations.filter { only == nil || only == $0.0 }
    guard !policies.isEmpty else { throw Invalid("unknown compute units") }
    var models = [MLModel]()
    for (name, units) in policies {
        let config = MLModelConfiguration()
        config.computeUnits = units
        let begin = DispatchTime.now().uptimeNanoseconds
        let model = try await MLModel.load(contentsOf: compiled, configuration: config)
        let loadMS = ms(begin)
        models.append(model)
        guard let meta = model.modelDescription.metadata[.creatorDefinedKey] as? [String:String],
              meta["precision"] == precision else { throw Invalid("precision mismatch") }
        let state: String
        if let language, let stateDigest {
            guard meta["language"] == language, meta["samples"] == "40960", meta["release_sha256"] == stateDigest
            else { throw Invalid("wrong release, language or shape") }
            state = stateDigest
        } else {
            guard let value = meta["synthetic_sha256"] else { throw Invalid("expected synthetic weights") }
            state = value
        }
        let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: config)
        try emit(["test": "plan", "requested": name, "precision": precision,
                  "compile_ms": compileMS, "load_ms": loadMS, "preferred": try describe(plan),
                  "observed": "unknown", "state_sha256": state, "mel_sha256": digest(mel),
                  "logits_sha256": digest(logits), "utc": ISO8601DateFormatter().string(from: Date())])
    }
    for round in 0..<7 {
        for slot in 0..<policies.count {
            let i = (round + slot) % policies.count
            let (values, predictMS, wallMS) = try autoreleasepool { try predict(models[i], mel) }
            try emit(["test": "coreml", "requested": policies[i].0, "precision": precision,
                      "round": round, "slot": slot, "warmup": round < 2, "predict_ms": predictMS,
                      "wall_ms": wallMS, "quality": try compare(values, reference)])
        }
    }
    // Keep hardware traces limited to seven calls on one input and one policy.
    if only == nil {
        for entry in entries {
            let (input, _, expected) = try loadCase(dir, entry)
            for (i, policy) in policies.enumerated() {
                let (values, _, _) = try autoreleasepool { try predict(models[i], input) }
                try emit(["test": "quality", "requested": policy.0, "precision": precision,
                          "name": entry.name, "mel_sha256": entry.mel.sha256,
                          "quality": try compare(values, expected)])
            }
        }
    }
}

do {
    var args = CommandLine.arguments
    let language = args.count > 3 && ["zh", "nan"].contains(args[3]) ? args.remove(at: 3) : nil
    guard (3...4).contains(args.count) && ["fp16","fp32"].contains(args[2]) else {
        throw Invalid("usage: swift -O tools/flash_coreml.swift FOLDER fp16|fp32 [zh|nan] [cpuOnly|cpuAndNeuralEngine|all]")
    }
    try await run(URL(fileURLWithPath: args[1]), args[2], language: language, only: args.count == 4 ? args[3] : nil)
} catch {
    FileHandle.standardError.write(Data("Flash Core ML: \(error)\n".utf8))
    exit(1)
}
