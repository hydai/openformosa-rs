// Inventory only. A listed device says nothing about model placement or latency.
import CoreML
import Foundation
import Metal

var report: [String: Any] = [
    "kind": "device_inventory",
    "os": ProcessInfo.processInfo.operatingSystemVersionString,
    "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory,
    "metal_device_visible": false,
]

if let gpu = MTLCreateSystemDefaultDevice() {
    report["metal_device_visible"] = true
    report["metal_device"] = gpu.name
    report["unified_memory"] = gpu.hasUnifiedMemory
    report["recommended_working_set_bytes"] = gpu.recommendedMaxWorkingSetSize
    if #available(macOS 26, *) {
        report["metal4_family"] = gpu.supportsFamily(.metal4)
    }
}
if #available(macOS 14, *) {
    report["coreml_devices"] = MLModel.availableComputeDevices.map { device -> String in
        switch device {
        case .cpu: return "cpu"
        case .gpu: return "gpu"
        case .neuralEngine: return "neuralEngine"
        @unknown default: return "unknown"
        }
    }.sorted()
}

let json = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
print(String(decoding: json, as: UTF8.self))
