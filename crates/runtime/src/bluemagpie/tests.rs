use super::*;
use serde_json::{Value, json};
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
};

fn locate(var: &str, dir: &str) -> PathBuf {
    env::var_os(var).map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../.local")
                .join(dir)
        },
        PathBuf::from,
    )
}
fn bytes(x: &[f32]) -> Vec<u8> {
    x.iter().copied().flat_map(f32::to_le_bytes).collect()
}
fn compare(x: &[f32], y: &[f32]) -> Value {
    let n = x.len().min(y.len());
    assert!(n > 0 && x.iter().chain(y).all(|a| a.is_finite()));
    let (mut peak, mut e, mut d) = (0f64, 0., 0.);
    for (&a, &b) in x.iter().zip(y) {
        let v = f64::from(a) - f64::from(b);
        peak = peak.max(v.abs());
        e += v * v;
        d += f64::from(b).powi(2);
    }
    json!({"count":x.len(),"compared":n,"sha256":crate::sha256(&bytes(x)),"max_abs":peak,"rmse":(e/n as f64).sqrt(),"relative_l2":(e/d.max(1e-30)).sqrt()})
}

fn reference(dir: &Path, c: &Value, layer: &str) -> Vec<f32> {
    let path = dir.join(format!("{}.{layer}", c["name"].as_str().unwrap()));
    let data = fs::read(path).unwrap();
    let info = &c["layers"][layer];
    assert_eq!(crate::sha256(&data), info["sha256"]);
    assert_eq!(data.len(), 4 * info["count"].as_u64().unwrap() as usize);
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[test]
#[ignore = "requires pinned weights and the local reference capture"]
fn parity() -> Result<()> {
    let dir = locate("MAGPIE_RUN_DIR", "magpie-run");
    let model_dir = locate("MAGPIE_MODEL_DIR", "magpie-fp32");
    let info: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/bluemagpie/v1/reference.json"
    ))?;
    let speaker = research_speaker_b(&model_dir)?;
    let tags = env::var("MAGPIE_DEVICES").unwrap_or("cpu,metal,tensor".into());
    for device in tags.split(',') {
        let s = Snapshot::open(&model_dir)?;
        for input in info["inputs"].as_array().unwrap() {
            let tokens = s
                .tokenizer
                .encode(input["normalized"].as_str().unwrap(), false)
                .unwrap();
            assert_eq!(json!(tokens.get_ids()), input["ids"]);
        }
        let model = match device {
            "cpu" => Model::cpu(s)?,
            "metal" | "tensor" => Model::metal(s, false, device == "tensor")?,
            "tiled" => Model::metal_tiled(s)?,
            "auto" => Model::auto(s)?,
            _ => panic!(),
        };
        for c in info["cases"].as_array().unwrap() {
            let name = c["name"].as_str().unwrap();
            let options = Options {
                steps: c["steps"].as_u64().unwrap() as _,
                max_patches: c["max"].as_u64().unwrap() as _,
                ..Options::default()
            };
            let voice = c["speaker"].as_bool().unwrap().then_some(&speaker);
            let mut out = model.speak(c["text"].as_str().unwrap(), voice, options)?;
            assert_eq!(out.chunks.len(), 1);
            let chunk = &out.chunks[0];
            let mut ids = vec![114826];
            ids.extend(out.trace["ids"].iter().map(|f| *f as u32));
            ids.push(114822);
            assert_eq!(json!(ids), c["ids"]);
            eprintln!(
                "{device} {name} {}/{} {:.1}ms",
                chunk.patches, c["generated"], out.wall_ms
            );
            let peak = out.audio.iter().copied().map(f32::abs).fold(0., f32::max);
            let clipped = out.audio.iter().filter(|x| x.abs() >= 1.).count();
            let path = dir.join(format!("{device}-{name}"));
            fs::write(path.with_extension("audio"), bytes(&out.audio))?;
            out.trace.insert("audio", out.audio);
            out.trace.insert("stop", chunk.stop_probabilities.clone());
            let mut layers = json!({});
            for layer in [
                "semantic", "adapted", "residual", "noise", "velocity", "local", "mu", "latent",
                "stop", "audio",
            ] {
                let x = &out.trace[layer];
                let y = reference(&dir, c, layer);
                let mut m = compare(x, &y);
                if let Some(len) = match layer {
                    "latent" => Some(256),
                    "mu" => Some(2048),
                    _ => None,
                } {
                    m["first"] = compare(&x[..len], &y[..len]);
                }
                eprintln!(
                    " {layer} max {:.2e} l2 {:.2e} first {:.2e}",
                    m["max_abs"].as_f64().unwrap(),
                    m["relative_l2"].as_f64().unwrap(),
                    m["first"]["relative_l2"].as_f64().unwrap_or_default()
                );
                layers[layer] = m;
            }
            let mut replay = Value::Null;
            if name == "mixed" {
                let history = reference(&dir, c, "latent");
                let forced = model.inner.speak(
                    &[c["normalized"].as_str().unwrap().to_owned()],
                    voice,
                    Options {
                        max_patches: history.len() / 256,
                        ..options
                    },
                    Some(&history),
                )?;
                replay = json!({"latent":compare(&forced.trace["latent"],&history),
                    "mu":compare(&forced.trace["mu"],&reference(&dir,c,"mu")),
                    "stop":compare(&forced.chunks[0].stop_probabilities,&reference(&dir,c,"stop")),
                    "audio":compare(&forced.audio,&reference(&dir,c,"audio"))});
                eprintln!("fixed history: {replay}");
            }
            let result = json!({"replay":replay,"device":device,"backend":model.backend,"case":name,"ids":ids,"wall_ms":out.wall_ms,"peak":peak,"clipped":clipped,"metrics":chunk,"layers":layers});
            let mut file = fs::File::create(path.with_extension("json"))?;
            writeln!(file, "{result}")?;
            if model.small_dit {
                let calls =
                    chunk.patches * (options.steps - 1.max((options.steps + 1) / 25)) * 12 * 7;
                assert_eq!(chunk.flow_small_dispatches, calls);
                assert_eq!(chunk.flow.tensor_dispatches, calls);
                assert_eq!(chunk.acoustic.flow_small_dispatches, 0);
            } else {
                assert_eq!(chunk.flow_small_dispatches, 0);
            }
            assert_eq!(c["reason"], chunk.reason);
            assert_eq!(c["generated"], chunk.patches);
            assert_eq!(c["layers"]["noise"]["sha256"], layers["noise"]["sha256"]);
            assert_eq!(clipped, 0);
            for key in ["semantic", "adapted", "residual", "velocity", "local"] {
                assert!(
                    layers[key]["relative_l2"].as_f64().unwrap() < 1e-4,
                    "{device}/{name}/{key}"
                );
            }
            assert!(layers["latent"]["first"]["relative_l2"].as_f64().unwrap() < 1e-4);
            assert!(layers["latent"]["relative_l2"].as_f64().unwrap() < 0.05);
            assert!(layers["audio"]["relative_l2"].as_f64().unwrap() < 0.1);
            assert!(layers["stop"]["max_abs"].as_f64().unwrap() < 0.01);
            if name == "mixed" {
                assert!(replay["audio"]["relative_l2"].as_f64().unwrap() < 1e-4);
            }
        }
    }
    Ok(())
}

#[test]
fn reject_bad_limits_and_empty_text() {
    let options = Options::default();
    for bad in [
        Options {
            steps: 1,
            ..options
        },
        Options {
            cfg: f32::NAN,
            ..options
        },
        Options {
            max_chars: 0,
            ..options
        },
        Options {
            max_patches: 257,
            ..options
        },
    ] {
        assert!(bad.chunks("測試。").is_err());
    }
    assert!(options.chunks(" \u{200b} ").is_err());
    assert!(options.chunks(&"一".repeat(4097)).is_err());
    assert!(
        Options {
            max_chars: 1,
            ..options
        }
        .chunks(&"二".repeat(65))
        .is_err()
    );
    assert_eq!(
        Options {
            max_chars: 4,
            ..options
        }
        .chunks("一二三四五六七八九")
        .unwrap(),
        ["一二三四", "五六七八", "九"]
    );
    assert_eq!(
        Options {
            max_chars: 5,
            ..options
        }
        .chunks("早安，臺灣。早安，臺灣。")
        .unwrap(),
        ["早安，臺灣", "。", "早安，臺灣", "。"]
    );
}
