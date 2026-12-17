use super::*;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

#[cfg(all(feature = "flash-validation", target_os = "macos"))]
mod release;

pub(super) fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/flash-synthetic.json"
    ))
    .unwrap()
}
pub(super) fn dir() -> PathBuf {
    std::env::var_os("FLASH_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.local/flash-v2"))
}
pub(super) fn signal(size: usize) -> Vec<i16> {
    let mut state = 1234u32;
    (0..size)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as i32 - 32768) as i16
        })
        .collect()
}

fn compare(data: &[f32], path: String, meta: &Value) -> Result<Value> {
    compare_file(data, dir().join(path), meta)
}

fn compare_file(data: &[f32], path: PathBuf, meta: &Value) -> Result<Value> {
    let bytes = fs::read(path)?;
    ensure!(
        crate::sha256(&bytes) == meta["sha256"] && bytes.len() == 4 * data.len(),
        "reference mismatch"
    );
    let mut max = 0f32;
    let mut at = 0;
    let mut squared = 0.;
    for (i, (&value, raw)) in data.iter().zip(bytes.as_chunks::<4>().0).enumerate() {
        let other = f32::from_le_bytes(*raw);
        ensure!(value.is_finite() && other.is_finite(), "non-finite sample");
        let error = (value - other).abs();
        if error > max {
            max = error;
            at = i;
        }
        squared += (error as f64).powi(2);
    }
    Ok(json!({"max_abs":max,"at":at,"rmse":(squared/data.len() as f64).sqrt()}))
}

#[test]
fn plan_and_mel_edges() -> Result<()> {
    let front = Frontend::default();
    let reference = fixture();
    for row in reference["frontend"].as_array().unwrap() {
        let n = row["samples"].as_u64().unwrap() as usize;
        let features = front.extract(&signal(n))?;
        assert_eq!(features.samples_24k, row["n_out"]);
        let field =
            |f: fn(&Frame) -> usize| json!(features.frames.iter().map(f).collect::<Vec<_>>());
        assert_eq!(field(|f| f.end), row["ends"]);
        assert_eq!(field(|f| f.chunk), row["chunks"]);
        if n > 0 {
            let tail = &features.mel[features.mel.len() - 8..];
            for (x, y) in tail.iter().zip(row["last_8"].as_array().unwrap()) {
                assert!(
                    (x - y.as_f64().unwrap() as f32).abs() < 1e-3,
                    "{n}: {x} {y}"
                );
            }
        }
    }
    let silence = front.extract(&[0; CHUNK])?;
    assert!(silence.mel.iter().all(|&x| x == 0.));
    assert_eq!(
        silence.encoder_frames().filter(|f| f.chunk == 1).count(),
        31
    );
    assert_eq!(silence.encoder_frames().last().unwrap().chunk, 2);
    assert!(front.extract(&vec![0; frontend::CAPACITY + 1]).is_err());
    Ok(())
}

#[test]
#[ignore = "generate .local/flash-v2 with tools/reference/capture_flash.py"]
fn full_frontend() -> Result<()> {
    let front = Frontend::default();
    let mut worst = (0f64, 0f64, 0f64);
    for row in fixture()["frontend"].as_array().unwrap() {
        let n = row["samples"].as_u64().unwrap() as usize;
        if n == 0 {
            continue;
        }
        let pcm = signal(n);
        let resampled = compare(
            &front.resample(&pcm),
            format!("pcm-{n}.f32le"),
            &row["resampled"],
        )?;
        let mel = compare(
            &front.extract(&pcm)?.mel,
            format!("mel-{n}.f32le"),
            &row["mel"],
        )?;
        println!(
            "{}",
            json!({"test":"frontend","samples":n,"resampled":resampled,"mel":mel})
        );
        worst.0 = worst.0.max(resampled["max_abs"].as_f64().unwrap());
        worst.1 = worst.1.max(mel["max_abs"].as_f64().unwrap());
        worst.2 = worst.2.max(mel["rmse"].as_f64().unwrap());
    }
    assert!(
        worst.0 <= 1e-6 && worst.1 <= 1e-3 && worst.2 <= 1e-4,
        "{worst:?}"
    );
    Ok(())
}

fn encoder_parity<E: crate::ops::Engine>(engine: E, name: &str) -> Result<()> {
    use network::Network;
    let reference = fixture();
    let weights = weights::Weights::synthetic(&dir(), &reference["state_sha256"])?;
    let model = network::Graph::new(engine, &weights)?;
    let frontend = Frontend::default();
    for row in reference["encoder"].as_array().unwrap() {
        let lang = row["language"].as_str().unwrap();
        let size = row["samples"].as_u64().unwrap() as usize;
        let mut session = model.start(lang)?;
        let features = frontend.extract(&signal(size))?;
        let (logits, time) = session.encode_from(&features, 0)?;
        if name == "metal4" && size == 20480 {
            assert!(time.tensor_dispatches > 0);
        }
        let ids = logits
            .as_chunks::<CLASSES>()
            .0
            .iter()
            .map(argmax)
            .collect::<Vec<_>>();
        let errors = compare(
            &logits,
            format!("logits-{lang}-{size}.f32le"),
            &row["logits"],
        )?;
        let count = ids
            .iter()
            .zip(row["frame_ids"].as_array().unwrap())
            .filter(|(x, y)| **x != **y)
            .count();
        println!(
            "{}",
            json!({"test":"encoder","device":name,"language":lang,"samples":size,"logits":errors,"wrong_ids":count,"time":time})
        );
        assert_eq!(
            json!(
                features
                    .encoder_frames()
                    .map(|f| f.chunk)
                    .collect::<Vec<_>>()
            ),
            row["chunks"]
        );
        assert_eq!(json!(ids), row["frame_ids"]);
        assert!(
            errors["max_abs"].as_f64().unwrap() < 1e-3 && errors["rmse"].as_f64().unwrap() < 1e-4
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires full-size synthetic Flash weights"]
fn cpu_encoder() -> Result<()> {
    encoder_parity(crate::ops::cpu::Cpu, "cpu")
}

#[test]
#[cfg(target_os = "macos")]
#[ignore = "requires synthetic Flash weights and Metal"]
fn metal_encoder() -> Result<()> {
    encoder_parity(crate::ops::metal::Metal::flash(false)?, "metal")?;
    encoder_parity(crate::ops::metal::Metal::flash(true)?, "metal4")
}

#[test]
fn mask_bounds_and_tied_logits() {
    let frames = [
        Frame { end: 600, chunk: 1 },
        Frame {
            end: 1080,
            chunk: 1,
        },
        Frame {
            end: 62040,
            chunk: 5,
        },
        Frame {
            end: 62520,
            chunk: 5,
        },
    ];
    assert_eq!(
        super::stack::geometry(&frames, 61440),
        [0., 2., 600., 0., 2., 1080., 0., 4., 62040., 1., 4., 62520.]
    );
    let mut row = [0.; CLASSES];
    row[8] = 1.;
    row[4] = 1.;
    assert_eq!(argmax(&row), 4);
}

fn empty_tokenizer() -> tokenizers::Tokenizer {
    // Synthetic weights have no vocabulary. Compare only raw and collapsed IDs.
    tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default())
}

struct Dummy(bool);
impl network::Network for Dummy {
    fn start(&self, _: &str) -> Result<Box<dyn network::Forward + '_>> {
        Ok(Box::new(Dummy(self.0)))
    }
}
impl network::Forward for Dummy {
    fn encode_from(&mut self, f: &Features, first: usize) -> Result<(Vec<f32>, crate::Timing)> {
        ensure!(!self.0, "injected error");
        let mut scores = vec![0.; (f.encoder_frames().count() - first) * CLASSES];
        for r in scores.as_chunks_mut::<CLASSES>().0 {
            r[9] = 1.;
        }
        Ok((scores, crate::Timing::default()))
    }
}

#[test]
fn stream_lifecycle() -> Result<()> {
    use crate::State;
    let frontend = Frontend::default();
    let tok = empty_tokenizer();
    let mut s = Session::new(&frontend, &Dummy(false), &tok, "zh")?;
    assert_eq!(s.state(), State::Ready);
    assert!(s.push(&[])?.is_empty());
    assert!(s.finish()?.ids.is_empty());
    assert!(s.finish().is_err() && s.push(&[0]).is_err());
    assert_eq!(s.state(), State::Finished);
    s.reset();
    assert!(s.push(&[0; CHUNK - 1])?.is_empty());
    assert_eq!(s.state(), State::Running);
    s.cancel()?;
    assert_eq!(s.state(), State::Cancelled);
    assert!(s.push(&[0]).is_err() && s.finish().is_err());
    for n in [1, 399, 400, 401, CHUNK - 1, CHUNK, CHUNK + 1, CHUNK * 2] {
        s.reset();
        let mut events = s.push(&vec![0; n])?;
        assert_eq!(events.len(), n / CHUNK);
        events.push(s.finish()?);
        assert_eq!(
            events.iter().map(|e| e.frame_ids.len()).sum::<usize>(),
            frontend.extract(&vec![0; n])?.encoder_frames().count()
        );
        assert_eq!(
            events
                .iter()
                .flat_map(|e| e.ids.clone())
                .collect::<Vec<_>>(),
            [9]
        );
        for (i, e) in events.iter().enumerate() {
            assert_eq!(e.sequence, i);
            assert_eq!(e.is_final, i == events.len() - 1);
        }
    }
    let mut failed = Session::new(&frontend, &Dummy(true), &tok, "zh")?;
    assert!(failed.push(&[0; CHUNK]).is_err());
    assert_eq!(failed.state(), State::Failed);
    assert!(failed.finish().is_err());
    failed.reset();
    assert!(failed.finish()?.is_final);
    Ok(())
}

fn hash_ids(ids: &[u32]) -> String {
    crate::sha256(
        &ids.iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}
fn replay(s: &mut Session<'_>, pcm: &[i16]) -> Result<Vec<Event>> {
    let mut out = vec![];
    let mut start = 0;
    for size in [1, CHUNK - 2, 17, CHUNK * 2 + 99, 398, 255]
        .into_iter()
        .cycle()
    {
        let end = (start + size).min(pcm.len());
        out.extend(s.push(&pcm[start..end])?);
        if end == pcm.len() {
            break;
        }
        start = end;
    }
    out.push(s.finish()?);
    Ok(out)
}
fn stream_parity(model: &dyn network::Network, name: &str) -> Result<()> {
    let front = Frontend::default();
    let tokenizer = empty_tokenizer();
    let fixture = fixture();
    assert!(model.start("unknown").is_err());
    for row in fixture["encoder"]
        .as_array()
        .unwrap()
        .iter()
        .chain([&fixture["rolling"]])
    {
        let lang = row["language"].as_str().unwrap();
        let size = row["samples"].as_u64().unwrap() as usize;
        let mut s = Session::new(&front, model, &tokenizer, lang)?;
        let events = replay(&mut s, &signal(size))?;
        let frames: Vec<_> = events
            .iter()
            .flat_map(|e| e.frame_ids.iter().copied())
            .collect();
        let ids: Vec<_> = events.iter().flat_map(|e| e.ids.iter().copied()).collect();
        let result = json!({"test":"stream","samples":size,"device":name,"language":lang,
            "frames":frames.len(),"frame_sha256":hash_ids(&frames),"ctc_sha256":hash_ids(&ids),
            "event_frames":events.iter().map(|e|e.frame_ids.len()).collect::<Vec<_>>()});
        println!("{result}");
        assert_eq!(events.len(), size / CHUNK + 1);
        if row["frame_ids"].is_null() {
            assert_eq!(result["frames"], row["frames"]);
            assert_eq!(result["frame_sha256"], row["frame_sha256"]);
            assert_eq!(result["ctc_sha256"], row["ctc_sha256"]);
        } else {
            let chunks = events
                .iter()
                .flat_map(|e| std::iter::repeat_n(e.sequence + 1, e.frame_ids.len()))
                .collect::<Vec<_>>();
            assert_eq!(json!(chunks), row["chunks"]);
            assert_eq!(json!(frames), row["frame_ids"]);
            assert_eq!(json!(ids), row["ids"]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires synthetic Flash weights"]
fn cpu_stream() -> Result<()> {
    let weights = weights::Weights::synthetic(&dir(), &fixture()["state_sha256"])?;
    stream_parity(&network::Graph::new(crate::ops::cpu::Cpu, &weights)?, "cpu")
}

#[test]
#[cfg(target_os = "macos")]
#[ignore = "requires synthetic Flash weights and Metal 4"]
fn metal_stream() -> Result<()> {
    let weights = weights::Weights::synthetic(&dir(), &fixture()["state_sha256"])?;
    for (device, tensor) in [("metal", false), ("metal4", true)] {
        stream_parity(
            &network::Graph::configured(
                crate::ops::metal::Metal::flash(tensor)?,
                &weights,
                true,
                true,
            )?,
            device,
        )?;
    }
    Ok(())
}

#[test]
#[cfg(target_os = "macos")]
#[ignore = "resident synthetic CPU / Metal / Metal 4 comparison"]
fn bench_synthetic() -> Result<()> {
    use std::time::Instant;
    let reference = fixture();
    let weights = weights::Weights::synthetic(&dir(), &reference["state_sha256"])?;
    let cpu = network::Graph::new(crate::ops::cpu::Cpu, &weights)?;
    let simd = network::Graph::new(crate::ops::metal::Metal::flash(false)?, &weights)?;
    let tensor = network::Graph::new(crate::ops::metal::Metal::flash(true)?, &weights)?;
    let front = Frontend::default();
    let tok = empty_tokenizer();
    let targets: [(&str, &dyn network::Network); 3] =
        [("cpu", &cpu), ("metal", &simd), ("metal4", &tensor)];
    for row in &reference["encoder"].as_array().unwrap()[2..] {
        let n = row["samples"].as_u64().unwrap() as usize;
        let lang = row["language"].as_str().unwrap();
        let pcm = signal(n);
        let mut sessions = targets
            .iter()
            .map(|(_, m)| Session::new(&front, *m, &tok, lang))
            .collect::<Result<Vec<_>>>()?;
        for round in 0..7 {
            for slot in 0..3 {
                let i = (round + slot) % 3;
                let s = &mut sessions[i];
                for stream in [round % 2 == 1, round % 2 == 0] {
                    s.reset();
                    let start = Instant::now();
                    let events = if stream {
                        replay(s, &pcm)?
                    } else {
                        vec![s.transcribe(&pcm)?]
                    };
                    let wall_ms = start.elapsed().as_secs_f64() * 1000.;
                    let frames: Vec<_> = events
                        .iter()
                        .flat_map(|e| e.frame_ids.iter().copied())
                        .collect();
                    let ids: Vec<_> = events.iter().flat_map(|e| e.ids.iter().copied()).collect();
                    assert_eq!(json!(frames), row["frame_ids"]);
                    assert_eq!(json!(ids), row["ids"]);
                    let timing: Vec<_> = events.iter().map(|e| e.timing).collect();
                    println!(
                        "{}",
                        json!({"test":"bench","device":targets[i].0,"samples":n,"language":lang,
                        "round":round,"slot":slot,"warmup":round<2,"stream":stream,"wall_ms":wall_ms,
                        "frame_sha256":hash_ids(&frames),"ctc_sha256":hash_ids(&ids),"timings":timing})
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[cfg(target_os = "macos")]
#[ignore = "fixed en Core ML input, synthetic weights, Metal 4"]
fn bench_fixed_encoder() -> Result<()> {
    use std::time::Instant;
    let reference = fixture();
    let row = &reference["encoder"][2];
    let weights = weights::Weights::synthetic(&dir(), &reference["state_sha256"])?;
    let cpu = network::Graph::new(crate::ops::cpu::Cpu, &weights)?;
    let simd = network::Graph::new(crate::ops::metal::Metal::flash(false)?, &weights)?;
    let tensor = network::Graph::new(crate::ops::metal::Metal::flash(true)?, &weights)?;
    let targets: [(&str, &dyn network::Network); 3] =
        [("cpu", &cpu), ("metal", &simd), ("metal4", &tensor)];
    let mut sessions = targets
        .iter()
        .map(|(_, m)| m.start("en"))
        .collect::<Result<Vec<_>>>()?;
    let mut features = Frontend::default().extract(&signal(20480))?;
    // Give every backend the exact same 127 x 128 PyTorch values.
    let raw = fs::read(dir().join("mel-20480.f32le"))?;
    let digest = crate::sha256(&raw);
    assert_eq!(digest, reference["frontend"][8]["mel"]["sha256"]);
    features.mel = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    for round in 0..7 {
        for slot in 0..3 {
            let i = (round + slot) % 3;
            let start = Instant::now();
            let (logits, timing) =
                objc2::rc::autoreleasepool(|_| sessions[i].encode_from(&features, 0))?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.;
            let ids = logits
                .as_chunks::<CLASSES>()
                .0
                .iter()
                .map(argmax)
                .collect::<Vec<_>>();
            assert_eq!(json!(ids), row["frame_ids"]);
            let errors = compare(&logits, "logits-en-20480.f32le".into(), &row["logits"])?;
            assert!(
                errors["max_abs"].as_f64().unwrap() < 1e-3
                    && errors["rmse"].as_f64().unwrap() < 1e-4
            );
            println!(
                "{}",
                json!({"test":"fixed","device":targets[i].0,"round":round,"slot":slot,
                "warmup":round<2,"timing":timing,"wall_ms":wall_ms,"frame_sha256":hash_ids(&ids),
                "mel_sha256":digest,"logits":errors})
            );
        }
    }
    Ok(())
}

// A strong narrow-band tone exposes rounding in quiet bins that wideband
// noise misses. Official CPU reference: round(29250*sin(2*pi*i/29)), i16,
// repeated to 10240 samples, scaled by 1/32768 and passed to FrontEnd.
#[test]
#[cfg(target_os = "macos")]
fn quiet_bin_in_tonal_input() -> Result<()> {
    let period = [
        0i16, 6288, 12282, 17701, 22293, 25843, 28184, 29207, 28865, 27173, 24210, 20115, 15080,
        9340, 3162, -3162, -9340, -15080, -20115, -24210, -27173, -28865, -29207, -28184, -25843,
        -22293, -17701, -12282, -6288,
    ];
    let pcm = period.into_iter().cycle().take(CHUNK).collect::<Vec<_>>();
    let features = Frontend::default().extract(&pcm)?;
    assert!((features.mel[7 * MELS + 102] + 1.1029307).abs() < 1e-5);
    Ok(())
}
