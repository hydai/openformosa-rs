//! Compare one decoder change at a time to live INT8 and D117.
//! Keep the ID vectors in memory only, to locate the first changed choice.
use super::{prefix_bench::digest, *};
use std::collections::BTreeMap;

fn first_difference(a: &[u32], b: &[u32]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .or_else(|| (a.len() != b.len()).then_some(a.len().min(b.len())))
}

#[test]
fn identify_first_changed_choice_or_early_stop() {
    assert_eq!(first_difference(&[2, 7], &[2, 7]), None);
    assert_eq!(first_difference(&[2, 7], &[3, 4]), Some(0));
    assert_eq!(first_difference(&[2, 7], &[2, 8, 3]), Some(1));
    assert_eq!(first_difference(&[2, 7], &[2]), Some(1));
    assert_eq!(first_difference(&[2], &[2, 7]), Some(1));
}

pub(super) fn signature(
    event: &Event,
    p: &EventProfile,
    (first, ids): &(Vec<f32>, Vec<u32>),
    reused: usize,
    candidate: Option<Candidate>,
) -> Result<Value> {
    let steps = event.decoder_steps;
    let t = event.decoder_timing;
    ensure!(
        steps > 0
            && first.len() == crate::TOKENS
            && ids.len() == steps
            && p.calls.len() == steps
            && p.calls[1..].iter().all(|c| c.rows == 1)
            && p.calls[0].rows * crate::HIDDEN == p.input.len()
            && reused == 0
            && t.prefetch_calls
                == usize::from(candidate == Some(Candidate::Prefetch)) * (steps - 1) * 22
            && t.split_attention_calls == 0
            && event.encoder_timing.tensor_dispatches == 45
            && t.tensor_dispatches == 210
            && t.int8_mlp_calls == 87 * (steps - 1)
            && t.half_head_calls == usize::from(candidate == Some(Candidate::Head)) * (steps - 1),
        "unexpected dispatches or decoder layout"
    );
    Ok(json!({
        "steps":steps,"rows":event.audio_rows,"final":event.final_text.is_some(),
        "input":digest(&p.input, f32::to_le_bytes),
        "first":digest(first,f32::to_le_bytes),"ids":digest(ids,u32::to_le_bytes),
        "partial":sha256(event.partial.as_bytes()),"committed":sha256(event.committed.as_bytes()),
        "encoder_tensor":event.encoder_timing.tensor_dispatches,"decoder_tensor":t.tensor_dispatches,
        "reused":reused
    }))
}

pub(super) fn baseline(card: &Value) -> Result<(Value, BTreeMap<String, Value>, String)> {
    let path = std::env::var_os("BLACKBEAR_FULL_PREFILL").context("set BLACKBEAR_FULL_PREFILL")?;
    let raw = fs::read_to_string(path)?;
    let mut logs = raw.lines().map(serde_json::from_str::<Value>);
    let header = logs.next().context("missing D117 header")??;
    ensure!(
        header["revision"] == card["revision"]
            && header["tensor_ops"] == true
            && header["reuse_prefix"] == false
            && header["tile_prefix"] != true,
        "need D117 TensorOps full prefill"
    );
    let mut reference = BTreeMap::new();
    for item in logs {
        let row = item?;
        let name = row["name"].as_str().context("clip name")?.to_string();
        ensure!(
            row["ok"] == true && reference.insert(name, row).is_none(),
            "invalid D117 case"
        );
    }
    ensure!(
        reference.len() == 30
            && card["cases"]
                .as_object()
                .is_some_and(|cases| cases.len() == 30),
        "incomplete corpus"
    );
    Ok((header, reference, sha256(raw.as_bytes())))
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Candidate {
    Head,
    Attention,
    FusedMlp,
    Prefetch,
}

fn experiment(partials_only: bool, candidate: Candidate) -> Result<()> {
    let (local, card, _) = fixture()?;
    let positions = if partials_only {
        int8_stages::positions()?
    } else {
        vec![]
    };
    let targets = if partials_only {
        int8_stages::targets(&card, &positions)?
    } else {
        Default::default()
    };
    let (header, reference, checksum) = baseline(&card)?;
    let tag = if partials_only { "partials" } else { "corpus" };
    let (folder, label) = match candidate {
        Candidate::Head => ("d123", "head"),
        Candidate::Attention => ("d126", "attention"),
        Candidate::FusedMlp => ("d128", "fused-mlp"),
        Candidate::Prefetch => ("d129", "int8-prefetch"),
    };
    let dir = local.join(folder);
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let file = format!("{label}-{tag}-{stamp}.jsonl");
    let mut out = fs::File::create_new(dir.join(&file))?;
    let order: &[bool] = if partials_only {
        &[false, true, true, false]
    } else {
        &[false, true]
    };
    let meta = json!({"device":header["device"],"source":card["source"],"revision":card["revision"],
        "positions":positions,"order":order,"tensor_ops":true,"int8_mlp":true,"baseline":checksum});
    writeln!(out, "{meta}")?;
    eprintln!("{file}");
    let mut control: Vec<Vec<u32>> = Vec::new();
    // Drop the first model before loading the second. The separate paced
    // experiment measures peak memory in independent processes.
    for (slot, &enabled) in order.iter().enumerate() {
        let snapshot = Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?;
        let head = enabled && candidate == Candidate::Head;
        let attention = enabled && candidate == Candidate::Attention;
        let fused = enabled && candidate == Candidate::FusedMlp;
        let prefetch = enabled && candidate == Candidate::Prefetch;
        let model = match (enabled, candidate) {
            (false, _) => Model::metal_int8(snapshot, true)?,
            (true, Candidate::Head) => Model::metal_int8_half_head(snapshot)?,
            (true, Candidate::Attention) => Model::metal_int8_half_attention(snapshot)?,
            (true, Candidate::FusedMlp) => Model::metal_int8_fused_mlp(snapshot)?,
            (true, Candidate::Prefetch) => Model::metal_int8_prefetch(snapshot)?,
        };
        ensure!(
            model.fallback.is_none() && header["device"] == model.backend(),
            "wrong device"
        );
        let mut checked = 0;
        for (name, row) in card["cases"].as_object().context("cases")? {
            if partials_only && !targets.contains_key(name) {
                continue;
            }
            let pcm = recording(&local, name, row)?;
            let (packets, tail) = pcm.as_chunks::<CHUNK>();
            let end = if partials_only {
                *targets[name].last().unwrap()
            } else {
                packets.len()
            };
            let expected = reference.get(name).context("missing D117 case")?["events"]
                .as_array()
                .context("D117 events")?;
            ensure!(
                expected.len() == packets.len() + 1,
                "incomplete D117 events"
            );
            let mut session = model.session(
                Options {
                    language: row["language"].as_str().context("missing language")?.into(),
                    ..Default::default()
                },
                Mode::Incremental,
            )?;
            session.set_profiling(true);
            for (i, base) in expected.iter().enumerate().take(end + 1) {
                let event = if let Some(packet) = packets.get(i) {
                    let mut events = session.push(packet)?;
                    ensure!(events.len() == 1, "missing partial");
                    events.pop().unwrap()
                } else {
                    ensure!(session.push(tail)?.is_empty(), "unexpected partial");
                    session.finish()?
                };
                ensure!(event.sequence == i, "unexpected packet");
                let sig = signature(
                    &event,
                    session.last_profile().context("missing decoder trace")?,
                    &session.trace,
                    session.last_reused_rows(),
                    enabled.then_some(candidate),
                )?;
                ensure!(
                    event.decoder_timing.half_attention_calls
                        == usize::from(attention) * (event.decoder_steps - 1) * 88,
                    "unexpected attention substitutions at {name} packet {i}"
                );
                let tokens = event.decoder_steps - 1;
                ensure!(
                    event.decoder_timing.fused_mlp_calls == usize::from(fused) * tokens * 29
                        && event.decoder_timing.int8_token_dispatches
                            == tokens * if fused { 411 } else { 469 },
                    "unexpected token dispatches at {name} packet {i}"
                );
                let changed = if slot != 0 {
                    first_difference(&control[checked], &session.trace.1)
                } else {
                    control.push(session.trace.1.clone());
                    None
                };
                let different = sig
                    .as_object()
                    .unwrap()
                    .iter()
                    .filter(|(k, v)| base[*k] != **v)
                    .map(|(k, _)| k.as_str())
                    .collect::<Vec<_>>();
                let mut record = json!({"slot":slot,"half_head":head,"name":name,"index":i,"signature":sig,
                    "int8_calls":event.decoder_timing.int8_mlp_calls,
                    "head_calls":event.decoder_timing.half_head_calls,
                    "first_changed_id_index":changed,"differences":different});
                if candidate != Candidate::Head {
                    record["half_attention"] = json!(attention);
                    record["attention_calls"] = json!(event.decoder_timing.half_attention_calls);
                }
                if matches!(candidate, Candidate::FusedMlp | Candidate::Prefetch) {
                    record["fused_mlp"] = json!(fused);
                    record["fused_mlp_calls"] = json!(event.decoder_timing.fused_mlp_calls);
                    record["token_dispatches"] = json!(event.decoder_timing.int8_token_dispatches);
                }
                if candidate == Candidate::Prefetch {
                    record["prefetch_kv"] = json!(prefetch);
                    record["prefetch_calls"] = json!(event.decoder_timing.prefetch_calls);
                }
                if partials_only && targets[name].contains(&i) {
                    // D122 call boundaries. No per-dispatch Metal counters.
                    let calls = &session.last_profile().context("missing calls")?.calls;
                    ensure!(
                        calls.iter().all(|c| c.gpu_ms.is_finite()
                            && c.gpu_ms > 0.
                            && c.wall_ms.is_finite()
                            && c.wall_ms > 0.),
                        "invalid step times"
                    );
                    record["calls"] = json!(calls);
                }
                writeln!(out, "{record}")?;
                ensure!(
                    different.is_empty() && changed.is_none(),
                    "{label}={enabled}, {name} packet {i}: changed {different:?}, first ID difference {changed:?}"
                );
                checked += 1;
            }
        }
        ensure!(checked == control.len() && checked > 0, "missing events");
        eprintln!("{tag}: slot={slot}, {label}={enabled}, {checked} matched");
    }
    Ok(())
}

#[test]
#[ignore = "D117 baseline, D121 positions, D114 speech, authorized BlackBear FP32 and Metal 4"]
fn partials() -> Result<()> {
    experiment(true, Candidate::Head)
}

#[test]
#[ignore = "D117 baseline, D114 speech, authorized BlackBear FP32 and Metal 4"]
fn corpus() -> Result<()> {
    experiment(false, Candidate::Head)
}

#[test]
#[ignore = "D117 baseline, D121 positions, D114 speech, authorized BlackBear FP32 and Metal 4"]
fn attention_partials() -> Result<()> {
    experiment(true, Candidate::Attention)
}

#[test]
#[ignore = "D117 baseline, D114 speech, authorized BlackBear FP32 and Metal 4"]
fn attention_corpus() -> Result<()> {
    experiment(false, Candidate::Attention)
}

#[test]
#[ignore = "D117 baseline, D121 positions, D114 speech, authorized BlackBear FP32 and Metal 4"]
fn fused_mlp_partials() -> Result<()> {
    experiment(true, Candidate::FusedMlp)
}

#[test]
#[ignore = "D117 baseline, D114 speech, authorized BlackBear FP32 and Metal 4"]
fn fused_mlp_corpus() -> Result<()> {
    experiment(false, Candidate::FusedMlp)
}

#[test]
#[ignore = "D117 baseline, D121 positions, D114 speech, authorized BlackBear FP32 and Metal 4"]
fn int8_prefetch_partials() -> Result<()> {
    experiment(true, Candidate::Prefetch)
}

#[test]
#[ignore = "D117 baseline, D114 speech, authorized BlackBear FP32 and Metal 4"]
fn int8_prefetch_corpus() -> Result<()> {
    experiment(false, Candidate::Prefetch)
}
