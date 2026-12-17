//! Local-only comparison against tools/reference/flash_release.py.
//! The report contains hashes, timings and counts, never decoded speech.
use super::*;
use crate::{
    ops::{cpu::Cpu, metal::Metal},
    sha256,
};
use network::{Graph, Network};
use std::{
    io::Write,
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

fn within_limit(error: &Value) -> bool {
    error["max_abs"].as_f64().is_some_and(|x| x <= 1e-3)
        && error["rmse"].as_f64().is_some_and(|x| x <= 1e-4)
}

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

fn input(root: &Path, row: &Value) -> Result<Vec<i16>> {
    let name = row["name"].as_str().unwrap();
    let data = fs::read(root.join(format!("{name}.s16le")))?;
    ensure!(
        sha256(&data) == row["pcm_sha256"]
            && data.len().is_multiple_of(2)
            && data.len() / 2 == row["samples"],
        "PCM mismatch: {name}"
    );
    Ok(data
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect())
}

fn validate(events: &[Event], row: &Value) -> Result<Value> {
    let mut frames = Vec::new();
    let mut ids = Vec::new();
    let mut committed = String::new();
    let mut first_text = None;
    let mut dispatches = 0;
    let mut gpu = 0.;
    for (i, event) in events.iter().enumerate() {
        ensure!(
            event.sequence == i && event.is_final == (i + 1 == events.len()),
            "event order"
        );
        if first_text.is_none() && !event.text.is_empty() {
            first_text = Some(i);
        }
        if event.is_final {
            ensure!(event.text.starts_with(&committed), "unstable text");
        } else {
            committed.push_str(&event.text);
        }
        frames.extend_from_slice(&event.frame_ids);
        ids.extend_from_slice(&event.ids);
        dispatches += event.timing.tensor_dispatches;
        gpu += event.timing.gpu_ms;
    }
    let text = sha256(events.last().unwrap().text.as_bytes());
    let expected = row["frames"].as_array().unwrap();
    ensure!(frames.len() == expected.len(), "frame count");
    let wrong: Vec<_> = frames
        .iter()
        .zip(expected)
        .enumerate()
        .filter_map(|(i, (a, b))| (*a != *b).then_some(i))
        .collect();
    Ok(
        json!({"frames":hash_ids(&frames),"ctc":hash_ids(&ids),"text":text,
        "wrong":wrong,"first_text":first_text,"gpu_ms":gpu,"tensor_dispatches":dispatches}),
    )
}

fn stream(session: &mut Session<'_>, pcm: &[i16]) -> Result<(Vec<Event>, Vec<f64>)> {
    let mut events = vec![];
    let mut times = vec![];
    // Irregular input boundaries. Measure the host time per completed acoustic
    // chunk, including the smaller pushes since the previous event.
    for (i, batch) in pcm.chunks(CHUNK).enumerate() {
        let t = Instant::now();
        let split = [1, 399, 3073, CHUNK - 1][i % 4].min(batch.len());
        events.extend(session.push(&batch[..split])?);
        events.extend(session.push(&batch[split..])?);
        if batch.len() < CHUNK {
            events.push(session.finish()?);
        }
        times.push(elapsed(t));
    }
    if pcm.len().is_multiple_of(CHUNK) {
        let t = Instant::now();
        events.push(session.finish()?);
        times.push(elapsed(t));
    }
    ensure!(times.len() == events.len(), "unexpected event count");
    Ok((events, times))
}

#[test]
#[ignore = "authorized Flash snapshot, reference fixtures and Metal 4"]
fn authorized_parity() -> Result<()> {
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local");
    let path = |key: &str, default: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .unwrap_or_else(|| local.join(default))
    };
    let dir = path("FLASH_RELEASE_DIR", "flash-real/official");
    let model = path("FLASH_MODEL", "blackbear-flash-fp32");
    let reference: Value = serde_json::from_slice(&fs::read(dir.join("reference.json"))?)?;
    let pin: Value = serde_json::from_str(REFERENCE)?;
    ensure!(
        reference["kind"] == "official-fp32"
            && reference["source"] == pin["commit"]
            && reference["model_sha256"] == pin["files"]["model.safetensors"]["sha256"],
        "reference mismatch"
    );
    let rows = reference["cases"].as_array().unwrap();
    ensure!(rows.len() == 30, "expected 30 cases");
    let t = Instant::now();
    let (weights, tokenizer) = weights::Weights::open(&model)?;
    let verify_ms = elapsed(t);
    let t = Instant::now();
    let cpu = Graph::new(Cpu, &weights)?;
    let cpu_ms = elapsed(t);
    let t = Instant::now();
    let simd = Graph::configured(Metal::flash(false)?, &weights, true, true)?;
    let simd_ms = elapsed(t);
    let t = Instant::now();
    let tensor = Graph::configured(Metal::flash(true)?, &weights, true, true)?;
    let tensor_ms = elapsed(t);
    let targets: [(&str, &dyn Network); 3] = [("cpu", &cpu), ("metal", &simd), ("metal4", &tensor)];
    let start = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let name = format!("native-{start}.jsonl");
    let mut report = fs::File::create_new(dir.join(&name))?;
    println!("Flash report: {name}");
    writeln!(
        report,
        "{}",
        json!({"test":"load","unix":start,"verify_ms":verify_ms,"cpu_ms":cpu_ms,"metal_ms":simd_ms,"metal4_ms":tensor_ms,
        "reference":sha256(&fs::read(dir.join("reference.json"))?),"model":reference["model_sha256"]})
    )?;
    let front = Frontend::default();
    let mut disagreements = 0;
    for lang in ["zh", "nan"] {
        let mut work = targets
            .iter()
            .map(|(_, m)| m.start(lang))
            .collect::<Result<Vec<_>>>()?;
        let mut sessions = targets
            .iter()
            .map(|(_, m)| Session::new(&front, *m, &tokenizer, lang))
            .collect::<Result<Vec<_>>>()?;
        let fixed = reference["fixed"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["language"] == lang)
            .unwrap();
        let mut features = front.extract(&input(&dir, fixed)?)?;
        let basename = fixed["name"].as_str().unwrap();
        let raw = fs::read(dir.join(format!("{basename}.mel")))?;
        ensure!(
            sha256(&raw) == fixed["mel"]["sha256"] && raw.len() == features.mel.len() * 4,
            "fixed mel"
        );
        features.mel = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        for round in 0..7 {
            for slot in 0..3 {
                let i = (slot + round) % 3;
                let t = Instant::now();
                let (values, timing) =
                    objc2::rc::autoreleasepool(|_| work[i].encode_from(&features, 0))?;
                let ms = elapsed(t);
                let frames = values
                    .as_chunks::<CLASSES>()
                    .0
                    .iter()
                    .map(argmax)
                    .collect::<Vec<_>>();
                let error = compare_file(
                    &values,
                    dir.join(format!("{basename}.logits")),
                    &fixed["logits"],
                )?;
                if json!(frames) != fixed["frames"] || !within_limit(&error) {
                    disagreements += 1;
                }
                writeln!(
                    report,
                    "{}",
                    json!({"test":"fixed","device":targets[i].0,"name":basename,"round":round,"slot":slot,
                    "wall_ms":ms,"timing":timing,"frames":hash_ids(&frames),"logits":error})
                )?;
            }
        }
        for (index, row) in rows.iter().filter(|r| r["language"] == lang).enumerate() {
            let label = row["name"].as_str().unwrap();
            let pcm = input(&dir, row)?;
            let features = front.extract(&pcm)?;
            let mel = compare_file(&features.mel, dir.join(format!("{label}.mel")), &row["mel"])?;
            ensure!(
                json!(
                    features
                        .encoder_frames()
                        .map(|f| f.chunk)
                        .collect::<Vec<_>>()
                ) == row["chunks"],
                "frame plan {label}"
            );
            for slot in 0..3 {
                let i = (slot + index) % 3;
                let s = &mut sessions[i];
                let (values, _) =
                    objc2::rc::autoreleasepool(|_| work[i].encode_from(&features, 0))?;
                let errors =
                    compare_file(&values, dir.join(format!("{label}.logits")), &row["logits"])?;
                s.reset();
                let t = Instant::now();
                let whole = s.transcribe(&pcm)?;
                let ms = elapsed(t);
                let whole = validate(&[whole], row)?;
                s.reset();
                let (events, steps) = stream(s, &pcm)?;
                let stream = validate(&events, row)?;
                let chunks = events
                    .iter()
                    .flat_map(|e| std::iter::repeat_n(e.sequence + 1, e.frame_ids.len()))
                    .collect::<Vec<_>>();
                ensure!(json!(chunks) == row["chunks"], "stream plan {label}");
                if !within_limit(&mel)
                    || !within_limit(&errors)
                    || !whole["wrong"].as_array().unwrap().is_empty()
                    || !stream["wrong"].as_array().unwrap().is_empty()
                    || whole["text"] != row["text_sha256"]
                    || stream["text"] != row["stream_sha256"]
                    || whole["ctc"] != stream["ctc"]
                    || whole["text"] != stream["text"]
                {
                    disagreements += 1;
                }
                writeln!(
                    report,
                    "{}",
                    json!({"test":"speech","device":targets[i].0,"name":label,"slot":slot,
                    "mel":mel,"logits":errors,"whole_ms":ms,"step_ms":steps,"whole":whole,"stream":stream})
                )?;
            }
            println!("checked {label}, cumulative failed checks: {disagreements}");
        }
    }
    ensure!(
        disagreements == 0,
        "{disagreements} release mismatches, see {name}"
    );
    Ok(())
}
