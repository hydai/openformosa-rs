//! Only the test build can pair synthetic ICE weights with public Structured SFT.
use super::*;
use crate::{HIDDEN, sha256};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[test]
fn checkpoint_threshold_includes_the_first_full_tile() {
    for (rows, save) in [
        (32, false),
        (63, false),
        (64, true),
        (65, true),
        (256, true),
    ] {
        assert!(!PrefixPolicy::Off.save(rows));
        assert!(PrefixPolicy::Always.save(rows));
        assert_eq!(PrefixPolicy::FullTile.save(rows), save);
    }
}

fn metric(x: &[f32], folder: &Path, name: &str, field: &str, row: &Value) -> Result<Value> {
    let meta = &row[field];
    let path = folder.join(format!("{name}.{field}"));
    let bytes = fs::read(&path).with_context(|| format!("reading {field}"))?;
    ensure!(
        sha256(&bytes) == meta["sha256"] && bytes.len() == x.len() * 4 && !x.is_empty(),
        "reference mismatch {name}.{field}"
    );
    let mut max = 0f64;
    let mut squared = 0f64;
    let mut at = 0;
    for (i, (&v, b)) in x.iter().zip(bytes.as_chunks::<4>().0).enumerate() {
        let e = (v as f64 - f32::from_le_bytes(*b) as f64).abs();
        ensure!(e.is_finite(), "nonfinite value");
        if e > max {
            max = e;
            at = i
        }
        squared += e * e;
    }
    Ok(json!({"max_abs":max,"rmse":(squared/x.len() as f64).sqrt(),"at":at}))
}

fn path(key: &str, default: &str) -> PathBuf {
    std::env::var_os(key).map(PathBuf::from).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../.local")
            .join(default)
    })
}

fn snapshot(dir: &Path, fixture: &Value) -> Result<Snapshot> {
    if fixture["kind"] == "release" {
        Snapshot::open(&path("BLACKBEAR_MODEL", "blackbear-full-fb9e3fb"))
    } else {
        Snapshot::synthetic(dir, &path("BARBET_MODEL", "barbet-sft-75c13b1"), fixture)
    }
}

fn check(model: &Model, dir: &Path, row: &Value, mode: Mode) -> Result<(Value, bool)> {
    let name = row["name"].as_str().unwrap();
    let opt = Options {
        language: row["language"].as_str().unwrap().into(),
        hotwords: serde_json::from_value(row["words"].clone())?,
        instruction: serde_json::from_value(row["instruction"].clone())?,
        limit: row["limit"].as_u64().unwrap() as usize,
    };
    let (prefix, suffix) = text::token_parts(&model.decoder.artifact, &opt.prompt()?, "")?;
    ensure!(
        json!(prefix) == row["prefix"]
            && json!(suffix) == row["suffix"]
            && json!(text::token_parts(&model.decoder.artifact, text::STREAM, "")?.0)
                == row["stream"],
        "token layout {name}"
    );
    let prompt = condition::condition(&model.tables, &model.decoder.artifact, &opt.acoustic()?)?;
    let raw = fs::read(dir.join(format!("{name}.s16le")))?;
    ensure!(
        sha256(&raw) == row["pcm_sha256"]
            && raw.len() == row["samples"].as_u64().unwrap() as usize * 2,
        "input {name}"
    );
    let pcm: Vec<_> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect();
    let mut session = model.session(opt, mode)?;
    let mut events = vec![];
    let start = Instant::now();
    for c in pcm.chunks(3073) {
        events.extend(session.push(c)?);
    }
    events.push(session.finish()?);
    let elapsed = start.elapsed().as_secs_f64() * 1e3;
    ensure!(
        session.finish().is_err() && session.push(&[0]).is_err(),
        "inactive session"
    );
    let mut previous = "";
    for (i, e) in events.iter().enumerate() {
        ensure!(
            e.sequence == i && e.final_text.is_some() == (i + 1 == events.len()),
            "event order"
        );
        if e.final_text.is_none() {
            ensure!(
                e.committed.starts_with(previous),
                "caption rewrote committed text"
            )
        }
        previous = &e.committed;
    }
    let sizes = events.iter().map(|e| e.audio_rows).collect::<Vec<_>>();
    if mode == Mode::Incremental {
        ensure!(
            json!(sizes) == row["sizes"],
            "wrong incremental grid {name}: {sizes:?}"
        )
    }
    let states = &session.states;
    let mut scores = json!({});
    let mut evaluate = |key: &str, data: &[f32]| -> Result<()> {
        scores[key] = metric(data, dir, name, key, row)?;
        Ok(())
    };
    evaluate("prompt", &prompt)?;
    evaluate("mel", &states.mel)?;
    for (i, key) in ["h50", "h25", "h12"].into_iter().enumerate() {
        let frames = states.frames.iter().step_by(2 << i);
        ensure!(
            json!(frames.clone().map(|f| f.end).collect::<Vec<_>>()) == row[key]["ends"]
                && json!(frames.map(|f| f.chunk).collect::<Vec<_>>()) == row[key]["chunks"],
            "stage times {name} {key}"
        );
        evaluate(key, &states.layers[i])?;
    }
    ensure!(
        states.audio.len() == sizes.last().unwrap() * HIDDEN,
        "audio length"
    );
    evaluate("bridge", &states.audio)?;
    if mode == Mode::Incremental {
        evaluate("incremental", &states.audio)?
    }
    evaluate("first", &session.trace.0)?;
    let ids = sha256(
        &session
            .trace
            .1
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let text = sha256(
        events
            .last()
            .unwrap()
            .final_text
            .as_ref()
            .unwrap()
            .as_bytes(),
    );
    let expected = &row["partials"][format!("{mode:?}")];
    let partials = events[..events.len() - 1]
        .iter()
        .map(|e| {
            json!({
                "committed":sha256(e.committed.as_bytes()), "partial":sha256(e.partial.as_bytes())
            })
        })
        .collect::<Vec<_>>();
    let captions = mode == Mode::Whole || json!(partials) == *expected;
    let ok =
        captions
            && ids == row["ids"]
            && text == row["text"]
            && scores.as_object().unwrap().values().all(|v| {
                v["max_abs"].as_f64().unwrap() <= 1e-3 && v["rmse"].as_f64().unwrap() <= 1e-4
            });
    let events = events
        .iter()
        .map(|e| {
            json!({
                "encoder":e.encoder_timing,"decoder":e.decoder_timing,"steps":e.decoder_steps,
                "int8_mlp_calls":e.decoder_timing.int8_mlp_calls,
                "half_head_calls":e.decoder_timing.half_head_calls,
                "half_attention_calls":e.decoder_timing.half_attention_calls,
                "fused_mlp_calls":e.decoder_timing.fused_mlp_calls,
                "prefetch_calls":e.decoder_timing.prefetch_calls,
                "int8_token_dispatches":e.decoder_timing.int8_token_dispatches,
                "committed":sha256(e.committed.as_bytes()),"partial":sha256(e.partial.as_bytes())
            })
        })
        .collect::<Vec<_>>();
    Ok((
        json!({"name":name,"mode":format!("{mode:?}"),"scores":scores,"sizes":sizes,
        "ids":ids,"text":text,"events":events,"captions":captions,"ok":ok,"wall_ms":elapsed}),
        ok,
    ))
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn full_parity() -> Result<()> {
    parity(&["cpu", "metal", "metal4"], DecodeKernel::Standard)
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn prefetch_parity() -> Result<()> {
    parity(&["metal", "metal4"], DecodeKernel::Prefetch)
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn int8_mlp_parity() -> Result<()> {
    parity(&["metal", "metal4"], DecodeKernel::Int8Mlp)
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn half_head_parity() -> Result<()> {
    parity(&["metal4"], DecodeKernel::Int8HalfHead)
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn half_attention_parity() -> Result<()> {
    parity(&["metal4"], DecodeKernel::Int8HalfAttention)
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn fused_mlp_parity() -> Result<()> {
    parity(&["metal4"], DecodeKernel::Int8FusedMlp)
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn int8_prefetch_parity() -> Result<()> {
    parity(&["metal4"], DecodeKernel::Int8Prefetch)
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn attention_matrix_parity() -> Result<()> {
    for kernel in [
        DecodeKernel::Int8Mlp,
        DecodeKernel::Int8HalfAttention,
        DecodeKernel::Int8Prefetch,
        DecodeKernel::Int8HalfAttentionPrefetch,
    ] {
        parity(&["metal4"], kernel)?;
    }
    Ok(())
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn audio_prefix_parity() -> Result<()> {
    parity(&["metal", "metal4"], DecodeKernel::AudioPrefix)
}

#[test]
#[ignore = "local ICE integration fixture, matching weights and Mac with Metal 4"]
fn tile_prefix_parity() -> Result<()> {
    check_parity(&["metal4"], DecodeKernel::AudioPrefix, true)
}

fn parity(devices: &[&str], kernel: DecodeKernel) -> Result<()> {
    check_parity(devices, kernel, false)
}

fn check_parity(devices: &[&str], kernel: DecodeKernel, tile: bool) -> Result<()> {
    let dir = path("BLACKBEAR_TEST_DIR", "ice-v2");
    let fixture: Value = serde_json::from_slice(&fs::read(dir.join("reference.json"))?)?;
    ensure!(
        fixture["kind"] == "synthetic-ice-sft" || fixture["kind"] == "release",
        "wrong fixture type"
    );
    let release = fixture["kind"] == "release";
    if release {
        let pins: Value = serde_json::from_str(REFERENCE)?;
        ensure!(
            fixture["source"] == pins["commit"]
                && fixture["revision"] == pins["revision"]
                && fixture["acoustic_sha256"] == pins["files"]["acoustic.safetensors"]["sha256"]
                && fixture["barbet_sha256"] == pins["files"]["barbet/model.safetensors"]["sha256"]
                && fixture["cases"].as_array().unwrap().len() == 9,
            "release reference"
        );
    } else {
        let pinned: Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/blackbear-synthetic.json"
        ))?;
        ensure!(fixture == pinned, "unexpected fixture");
    }
    let epoch = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let tag = match kernel {
        DecodeKernel::Standard => "",
        DecodeKernel::Prefetch => "prefetch-",
        DecodeKernel::Int8Mlp => "int8-mlp-",
        DecodeKernel::Int8HalfHead => "half-head-",
        DecodeKernel::Int8HalfAttention => "half-attention-",
        DecodeKernel::Int8FusedMlp => "fused-mlp-",
        DecodeKernel::Int8Prefetch => "int8-prefetch-",
        DecodeKernel::Int8HalfAttentionPrefetch => "attention-prefetch-",
        DecodeKernel::AudioPrefix if tile => "tile-prefix-",
        DecodeKernel::AudioPrefix => "prefix-",
    };
    let path = dir.join(format!("{tag}native-{epoch}.jsonl"));
    let mut log = fs::File::create_new(path)?;
    let mut long = if release {
        Some(fs::File::create_new(
            dir.join(format!("{tag}long-{epoch}.jsonl")),
        )?)
    } else {
        None
    };
    println!("BlackBear report {tag}native-{epoch}.jsonl");
    let mut failed = 0;
    for &device in devices {
        let snapshot = snapshot(&dir, &fixture)?;
        let model = if device == "cpu" {
            Model::cpu(snapshot)?
        } else if tile {
            ensure!(
                device == "metal4" && kernel == DecodeKernel::AudioPrefix,
                "wrong tile backend"
            );
            Model::metal_tile_prefix(snapshot)?
        } else if kernel == DecodeKernel::AudioPrefix {
            Model::metal_prefix(snapshot, device == "metal4")?
        } else if kernel == DecodeKernel::Int8HalfHead {
            ensure!(device == "metal4", "need TensorOps for FP16 head");
            Model::metal_int8_half_head(snapshot)?
        } else if kernel == DecodeKernel::Int8HalfAttention {
            ensure!(device == "metal4", "need TensorOps for FP16 attention");
            Model::metal_int8_half_attention(snapshot)?
        } else if kernel == DecodeKernel::Int8FusedMlp {
            ensure!(device == "metal4", "need TensorOps for fused INT8 MLP");
            Model::metal_int8_fused_mlp(snapshot)?
        } else if kernel == DecodeKernel::Int8Prefetch {
            ensure!(device == "metal4", "need TensorOps for INT8 prefetch");
            Model::metal_int8_prefetch(snapshot)?
        } else if kernel == DecodeKernel::Int8HalfAttentionPrefetch {
            ensure!(device == "metal4", "need TensorOps for D130");
            Model::metal_int8_half_attention_prefetch(snapshot)?
        } else if kernel == DecodeKernel::Int8Mlp {
            Model::metal_int8(snapshot, device == "metal4")?
        } else if kernel == DecodeKernel::Prefetch {
            Model::metal_prefetch(snapshot, device == "metal4")?
        } else {
            Model::metal(
                snapshot,
                false,
                MetalOptions {
                    split_k: false,
                    tensor_ops: device == "metal4",
                },
            )?
        };
        if device == "metal4" && kernel == DecodeKernel::Standard {
            prefill_pairs(&model.decoder, &dir, &fixture, epoch)?;
        }
        let mut empty = model.session(Options::default(), Mode::Incremental)?;
        ensure!(
            empty.finish()?.final_text.as_deref() == Some(NO_SPEECH),
            "empty"
        );
        let mut cancelled = model.session(Options::default(), Mode::Whole)?;
        ensure!(cancelled.push(&vec![0; CAPACITY + 1]).is_err(), "capacity");
        cancelled.cancel()?;
        ensure!(cancelled.finish().is_err(), "cancelled");
        cancelled.reset();
        ensure!(
            cancelled.state() == State::Ready
                && cancelled.finish()?.final_text.as_deref() == Some(NO_SPEECH),
            "reset"
        );
        drop((empty, cancelled));
        let mut recycled = model.session(
            Options {
                limit: 2,
                ..Default::default()
            },
            Mode::Incremental,
        )?;
        let before = recycled.push(&vec![0; CHUNK])?;
        let first = recycled.finish()?;
        ensure!(
            recycled.last_profile().is_none(),
            "profiling must be opt-in"
        );
        recycled.set_profiling(true);
        recycled.reset();
        let after = recycled.push(&vec![0; CHUNK])?;
        let profile = recycled.last_profile().context("missing partial profile")?;
        ensure!(
            profile.calls.len() == after[0].decoder_steps
                && profile.calls[0].rows > after[0].audio_rows
                && profile.calls[1..].iter().all(|c| c.rows == 1),
            "profile shape"
        );
        let second = recycled.finish()?;
        let profile = recycled.last_profile().context("missing final profile")?;
        let gpu_ms: f64 = profile.calls.iter().map(|c| c.gpu_ms).sum();
        ensure!(
            profile.calls.len() == second.decoder_steps
                && (gpu_ms - second.decoder_timing.gpu_ms).abs() < 1e-6,
            "profile counters"
        );
        recycled.reset();
        ensure!(recycled.last_profile().is_none(), "stale profile");
        recycled.finish()?;
        ensure!(recycled.last_profile().is_none(), "empty decode");
        ensure!(
            before[0].sequence == after[0].sequence
                && before[0].partial == after[0].partial
                && first.final_text == second.final_text
                && first.audio_rows == second.audio_rows,
            "nonempty reset"
        );
        drop(recycled);
        for row in fixture["cases"].as_array().unwrap() {
            for mode in [Mode::Whole, Mode::Incremental, Mode::Replay] {
                let (mut result, ok) = check(&model, &dir, row, mode)?;
                for event in result["events"].as_array().unwrap() {
                    let steps = event["steps"].as_u64().unwrap();
                    let head = kernel == DecodeKernel::Int8HalfHead;
                    let both = kernel == DecodeKernel::Int8HalfAttentionPrefetch;
                    let attention = both || kernel == DecodeKernel::Int8HalfAttention;
                    let fused = kernel == DecodeKernel::Int8FusedMlp;
                    let prefetch = both || kernel == DecodeKernel::Int8Prefetch;
                    if kernel == DecodeKernel::Int8Mlp || attention || prefetch {
                        let tokens = steps.saturating_sub(1);
                        ensure!(
                            event["prefetch_calls"] == tokens * 22 * u64::from(prefetch)
                                && event["int8_token_dispatches"] == tokens * 469,
                            "unexpected INT8 prefetch dispatches"
                        );
                    }
                    let expected = if kernel == DecodeKernel::Int8Mlp
                        || head
                        || attention
                        || fused
                        || prefetch
                    {
                        steps.saturating_sub(1) * 87
                    } else {
                        0
                    };
                    ensure!(
                        event["int8_mlp_calls"] == expected,
                        "unexpected INT8 MLP count"
                    );
                    ensure!(
                        event["fused_mlp_calls"]
                            == if fused {
                                steps.saturating_sub(1) * 29
                            } else {
                                0
                            },
                        "unexpected fused MLP count"
                    );
                    ensure!(
                        event["half_head_calls"] == if head { steps.saturating_sub(1) } else { 0 },
                        "unexpected FP16 head count"
                    );
                    ensure!(
                        event["half_attention_calls"]
                            == if attention {
                                steps.saturating_sub(1) * 88
                            } else {
                                0
                            },
                        "unexpected FP16 attention count"
                    );
                }
                result["device"] = json!(device);
                result["observed"] = json!(model.backend());
                result["kind"] = fixture["kind"].clone();
                result["state"] = fixture["state_sha256"].clone();
                result["decoder"] = fixture["barbet_sha256"].clone();
                writeln!(log, "{result}")?;
                failed += usize::from(!ok);
            }
        }
        if let Some(file) = long.as_mut() {
            let case = &fixture["long"];
            let bytes = fs::read(dir.join("long.s16le"))?;
            ensure!(
                sha256(&bytes) == case["pcm_sha256"] && bytes.len() % 2 == 0,
                "long audio fingerprint"
            );
            let pcm: Vec<_> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b))
                .collect();
            let spans = windows::spans(&pcm);
            ensure!(
                pcm.len() > CAPACITY
                    && case["samples"] == pcm.len()
                    && json!(spans) == case["spans"],
                "long audio windows"
            );
            let start = Instant::now();
            let text = model.transcribe(&pcm, Options::default())?;
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            let digest = sha256(text.as_bytes());
            let ok = digest == case["text"];
            writeln!(
                file,
                "{}",
                json!({"device":device,"observed":model.backend(),"spans":spans,
                "pcm_sha256":case["pcm_sha256"],"wall_ms":elapsed,"text":digest,"ok":ok})
            )?;
            failed += usize::from(!ok);
        }
    }
    ensure!(
        failed == 0,
        "{failed} mismatches, inspect {tag}native-{epoch}.jsonl"
    );
    Ok(())
}

// Both sessions use one prefill call and the same KV capacity. With exactly
// n scratch rows the graph cannot round up. With 256 it can use a 64-row tile.
fn prefill_pairs(decoder: &crate::Model, dir: &Path, fixture: &Value, epoch: u64) -> Result<()> {
    let mut log = fs::File::create_new(dir.join(format!("prefill-{epoch}.jsonl")))?;
    for row in fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["name"] == "exact" || r["name"] == "hotwords")
    {
        let name = row["name"].as_str().unwrap();
        let raw = fs::read(dir.join(format!("{name}.bridge")))?;
        ensure!(sha256(&raw) == row["bridge"]["sha256"], "bridge digest");
        let mut input = decoder
            .artifact
            .embeddings(&serde_json::from_value::<Vec<u32>>(row["prefix"].clone())?)?;
        input.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b)),
        );
        input.extend(
            decoder
                .artifact
                .embeddings(&serde_json::from_value::<Vec<u32>>(row["suffix"].clone())?)?,
        );
        let n = input.len() / HIDDEN;
        ensure!(
            n < 256 && !n.is_multiple_of(64),
            "expected an unaligned prompt"
        );
        let mut work = [decoder.session(256, n)?, decoder.session(256, 256)?];
        let mut first = None;
        for round in 0..7 {
            for slot in 0..2 {
                let index = (round + slot) % 2;
                let session = &mut work[index];
                session.reset();
                let start = Instant::now();
                let out = session.push_embeddings(&input)?;
                let wall_ms = start.elapsed().as_secs_f64() * 1000.;
                let timing = session.timing();
                let metric = metric(&out[..crate::TOKENS], dir, name, "first", row)?;
                let id = crate::greedy(&out)?;
                ensure!(
                    session.position() == n
                        && (timing.tensor_dispatches > 0) == (index == 1)
                        && metric["max_abs"].as_f64().unwrap() <= 1e-3
                        && metric["rmse"].as_f64().unwrap() <= 1e-4
                        && *first.get_or_insert(id) == id,
                    "multimodal prefill mismatch"
                );
                writeln!(
                    log,
                    "{}",
                    json!({"name":name,"tokens":n,"round":round,"slot":slot,"tiled":index==1,
                    "wall_ms":wall_ms,"timing":timing,"error":metric,"first_sha256":sha256(&id.to_le_bytes())})
                )?;
            }
        }
    }
    Ok(())
}
