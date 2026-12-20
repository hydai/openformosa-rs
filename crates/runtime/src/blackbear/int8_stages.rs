//! D122. Rebuild each selected partial from the first audio packet. Log
//! fingerprints for the entire history, dispatch timers only at the targets.
use super::{prefix_bench::digest, *};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

pub(super) type Targets = BTreeMap<String, BTreeSet<usize>>;

pub(super) fn targets(card: &Value, positions: &[(String, usize)]) -> Result<Targets> {
    ensure!(
        !positions.is_empty() && positions.windows(2).all(|p| p[0] < p[1]),
        "need sorted, unique partial positions"
    );
    let mut targets = Targets::new();
    for (name, index) in positions {
        let samples = card["cases"]
            .get(name)
            .and_then(|r| r["samples"].as_u64())
            .context("unknown recording")?;
        ensure!(*index < samples as usize / CHUNK, "not a complete packet");
        targets.entry(name.clone()).or_default().insert(*index);
    }
    Ok(targets)
}

#[test]
fn only_ordered_partials_from_the_pinned_corpus() {
    let card = json!({"cases":{"one":{"samples":2*CHUNK+1}}});
    let first = ("one".to_string(), 0);
    let second = ("one".to_string(), 1);
    assert_eq!(
        targets(&card, &[first.clone(), second.clone()]).unwrap()["one"].len(),
        2
    );
    for bad in [
        vec![],
        vec![first.clone(), first.clone()],
        vec![second, first],
        vec![("one".into(), 2)],
        vec![("other".into(), 0)],
    ] {
        assert!(targets(&card, &bad).is_err());
    }
}

fn clip(
    session: &mut Session<'_>,
    probe: &Probe,
    variant: Variant,
    pcm: &[i16],
    positions: &BTreeSet<usize>,
) -> Result<Vec<Value>> {
    session.reset();
    session.set_profiling(true);
    let mut events = Vec::new();
    let last = *positions.last().context("no target partial")?;
    let origin = Instant::now();
    let (packets, _) = pcm.as_chunks::<CHUNK>();
    for (index, packet) in packets.iter().take(last + 1).enumerate() {
        let target = positions.contains(&index);
        // Rebuild the committed answer using the same variant on earlier packets.
        probe.start(if target || variant == Variant::Int8Mamba {
            variant
        } else if variant.quantized() {
            Variant::Int8
        } else {
            Variant::Control
        });
        let start_ns = origin.elapsed().as_nanos();
        let partials = session.push(packet)?;
        let end_ns = origin.elapsed().as_nanos();
        let [event] = partials.as_slice() else {
            anyhow::bail!("expected one partial");
        };
        let steps = event.decoder_steps;
        let samples = probe.finish(steps)?;
        let profile = session.last_profile().context("missing profile")?;
        let (scores, ids) = &session.trace;
        let rows = profile.calls[0].rows;
        let timing = event.decoder_timing;
        ensure!(
            event.sequence == index
                && event.final_text.is_none()
                && !scores.is_empty()
                && ids.len() == steps
                && profile.calls.len() == steps
                && (2..=256).contains(&rows)
                && profile.input.len() == rows * crate::HIDDEN
                && profile.calls[1..].iter().all(|c| c.rows == 1)
                && event.encoder_timing.tensor_dispatches == 45
                && timing.tensor_dispatches == 210
                && timing.int8_mlp_calls
                    == if variant.quantized() {
                        (steps - 1) * 87
                    } else {
                        0
                    },
            "unexpected input, dispatches or trace at {index}"
        );
        let mut record = json!({
            "index":index, "rows":event.audio_rows, "steps":steps, "prefill_rows":rows,
            "input":digest(&profile.input, f32::to_le_bytes),
            "first":digest(scores, f32::to_le_bytes), "ids":digest(ids, u32::to_le_bytes),
            "partial":sha256(event.partial.as_bytes()), "committed":sha256(event.committed.as_bytes()),
            "encoder_tensor":event.encoder_timing.tensor_dispatches,
            "decoder_tensor":timing.tensor_dispatches, "int8_calls":timing.int8_mlp_calls,
        });
        if target {
            record["start_ns"] = json!(start_ns);
            record["end_ns"] = json!(end_ns);
            record["decoder"] = json!(timing);
            record["profile"] = json!(profile);
            record["samples"] = json!(samples);
        }
        events.push(record);
    }
    ensure!(events.len() == last + 1, "truncated speech history");
    Ok(events)
}

pub(super) fn positions() -> Result<Vec<(String, usize)>> {
    let path =
        std::env::var_os("BLACKBEAR_TAIL_POSITIONS").context("set BLACKBEAR_TAIL_POSITIONS")?;
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

#[test]
#[ignore = "D121 partial positions, D114 speech, authorized BlackBear FP32 and Metal 4 counters"]
fn replay_partials() -> Result<()> {
    experiment(false)
}

#[test]
#[ignore = "D133 fixed positions, D117 control, authorized BlackBear and Metal 4"]
fn half_mamba() -> Result<()> {
    experiment(true)
}

fn experiment(mamba: bool) -> Result<()> {
    use Variant::{Control, Counters, Int8, Int8Counters, Int8Mamba};
    let (local, card, _) = fixture()?;
    let positions = positions()?;
    let targets = targets(&card, &positions)?;
    let mut model = Model::metal(
        Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?,
        false,
        MetalOptions {
            tensor_ops: true,
            split_k: false,
        },
    )?;
    drop(model.decoder.network);
    let probe = Probe::quant_probe()?;
    let graph = crate::graph::Graph::new(probe.clone(), &model.decoder.artifact)?;
    let pack = objc2::rc::autoreleasepool(|_| probe.pack_mlp(graph.mlp_weights(), 32, Int8))?;
    let bytes = if mamba {
        objc2::rc::autoreleasepool(|_| probe.pack_mamba(graph.mamba_weights()))?
    } else {
        0
    };
    model.decoder.network = Box::new(graph);
    let dir = local.join(if mamba { "d133" } else { "d122" });
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let file = format!("stages-{stamp}.jsonl");
    let mut out = fs::File::create_new(dir.join(&file))?;
    eprintln!("{}: {file}", model.backend());
    let mut header = json!({"device":model.backend(),"tensor_ops":true,"revision":card["revision"],
        "source":card["source"],"positions":positions,"pack":pack});
    let order: &[Variant] = if mamba {
        let (base, reference, checksum) = half_head_bench::baseline(&card)?;
        ensure!(
            base["device"] == model.backend() && model.fallback.is_none(),
            "wrong backend"
        );
        let mut checked = 0;
        for (name, history) in &reference {
            let row = &card["cases"][name];
            let pcm = recording(&local, name, row)?;
            let mut session = model.session(
                Options {
                    language: row["language"].as_str().context("language")?.into(),
                    ..Default::default()
                },
                Mode::Incremental,
            )?;
            let expected = history["events"].as_array().context("D117 history")?;
            for variant in [Int8, Int8Mamba] {
                let events = quant_bench::clip(&mut session, &probe, variant, &pcm)?;
                ensure!(events.len() == expected.len(), "truncated history");
                for (i, (e, target)) in events.iter().zip(expected).enumerate() {
                    ensure!(
                        [
                            "first",
                            "ids",
                            "steps",
                            "rows",
                            "final",
                            "partial",
                            "committed"
                        ]
                        .iter()
                        .all(|k| e[*k] == target[*k]),
                        "changed {variant:?} choices or text at {name} packet {i}"
                    );
                    checked += 1;
                }
            }
        }
        ensure!(checked == 480, "incomplete verification");
        header["verified"] = json!(checked);
        header["baseline"] = json!(checksum);
        header["mamba_bytes"] = json!(bytes);
        &[Int8, Int8Mamba, Int8Mamba, Int8]
    } else {
        &[
            Control,
            Int8,
            Counters,
            Int8Counters,
            Int8Counters,
            Counters,
            Int8,
            Control,
        ]
    };
    writeln!(out, "{header}")?;
    for (slot, &variant) in order.iter().enumerate() {
        for (index, (name, indices)) in targets.iter().enumerate() {
            let row = &card["cases"][name];
            let pcm = recording(&local, name, row)?;
            let mut session = model.session(
                Options {
                    language: row["language"].as_str().context("missing language")?.into(),
                    ..Default::default()
                },
                Mode::Incremental,
            )?;
            if !mamba && slot == 0 && index == 0 {
                for warm in [Control, Int8] {
                    clip(&mut session, &probe, warm, &pcm, indices)?;
                }
            }
            let events = clip(&mut session, &probe, variant, &pcm, indices)?;
            let record = json!({"slot":slot,"variant":variant,"name":name,"events":events});
            writeln!(out, "{record}")?;
        }
        eprintln!("pass {}: {variant:?}", slot + 1);
    }
    Ok(())
}
