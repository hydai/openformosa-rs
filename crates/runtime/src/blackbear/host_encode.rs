//! D127. Keep the entire lead-in to each short final event. Balance the
//! probe order separately from the order of the three weight configurations.
use super::{
    half_head_bench::baseline,
    head_windows::{Extra, load, replay},
    *,
};
use crate::ops::metal::ProbeMode;
use std::time::Instant;

fn schedule(reverse: bool) -> [&'static str; 3] {
    if reverse {
        ["BC", "AA", "CB"]
    } else {
        ["A", "CBBC", "A"]
    }
}

fn measurement_order(slot: usize, reverse: bool) -> [bool; 2] {
    let first = (slot >= 3) ^ reverse;
    [first, !first]
}

#[test]
fn balanced_probes() {
    for reverse in [false, true] {
        let blocks = schedule(reverse);
        let slots = blocks.concat();
        assert!(blocks.iter().all(|b| b.chars().all(|v| v == 'A')
            || (b.contains('B') && b.contains('C') && !b.contains('A'))));
        for variant in ['A', 'B', 'C'] {
            let orders: Vec<_> = slots
                .match_indices(variant)
                .map(|(slot, _)| measurement_order(slot, reverse))
                .collect();
            assert_eq!(orders, [[reverse, !reverse], [!reverse, reverse]]);
        }
    }
}

#[test]
#[ignore = "D117 full prefill, authorized BlackBear FP32 and Metal 4, run alone"]
fn paced() -> Result<()> {
    let (local, card, _) = fixture()?;
    let (header, reference, checksum) = baseline(&card)?;
    let reverse = match std::env::var("BLACKBEAR_ENCODE_ORDER")?.as_str() {
        "A" => false,
        "B" => true,
        _ => anyhow::bail!("BLACKBEAR_ENCODE_ORDER must be A or B"),
    };
    let order = schedule(reverse);
    let mut clips = Vec::new();
    for (name, samples, steps) in [
        ("mixed-04", 12 * CHUNK + 16, 150),
        ("mixed-03", 13 * CHUNK + 528, 211),
    ] {
        let row = &card["cases"][name];
        ensure!(row["language"] == "zh", "wrong language");
        let pcm = recording(&local, name, row)?;
        let events = reference[name]["events"]
            .as_array()
            .context("missing reference events")?;
        ensure!(
            pcm.len() == samples
                && events.len() == samples.div_ceil(CHUNK)
                && events
                    .iter()
                    .filter_map(|e| e["steps"].as_u64())
                    .sum::<u64>()
                    == steps,
            "wrong clip or history for {name}"
        );
        clips.push((name, pcm));
    }
    if reverse {
        clips.reverse();
    }
    let warm_pcm = &clips[usize::from(!reverse)].1[..2 * CHUNK];
    let dir = local.join("d127");
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let file = format!("encode-{}-{stamp}.jsonl", &order[0][..1]);
    let mut out = fs::File::create_new(dir.join(&file))?;
    eprintln!("{file}");
    let meta = json!({"device":header["device"],"source":card["source"],"revision":card["revision"],
        "tensor_ops":true,"int8_mlp":true,"half_head":false,"baseline":checksum,"order":order});
    writeln!(out, "{meta}")?;
    let mut slot = 0;
    for (index, block) in order.into_iter().enumerate() {
        let start = Instant::now();
        let snapshot = Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?;
        let verify_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let extra = if block.contains('A') {
            Extra::None
        } else {
            Extra::Attention
        };
        let (model, probe) = load(snapshot, extra)?;
        let model_ms = start.elapsed().as_secs_f64() * 1e3;
        ensure!(header["device"] == model.backend(), "different device");
        let start = Instant::now();
        let mut session = model.session(Options::default(), Mode::Incremental)?;
        let session_ms = start.elapsed().as_secs_f64() * 1e3;
        for variant in block.chars() {
            ensure!(
                (variant == 'A') == (probe.attention_bytes == 0),
                "wrong resident weights"
            );
            probe.use_attention.set(variant == 'B');
            for detailed in measurement_order(slot, reverse) {
                probe.mode.set(if detailed {
                    ProbeMode::Layers
                } else {
                    ProbeMode::Plain
                });
                let warm = replay(
                    &mut session,
                    &probe,
                    warm_pcm,
                    &reference["mixed-03"],
                    false,
                )?;
                ensure!(warm.iter().any(|e| e["int8_calls"] != 0), "no token warmup");
                drop(warm);
                let mut results = Vec::new();
                for (name, pcm) in &clips {
                    let events = replay(&mut session, &probe, pcm, &reference[*name], true)
                        .with_context(|| format!("slot {slot} {variant} {name}"))?;
                    results.push(json!({"name":name,"events":events}));
                }
                let row = json!({"slot":slot,"load":index,"variant":variant,"detailed":detailed,
                    "packed_bytes":probe.attention_bytes,"verify_ms":verify_ms,"model_ms":model_ms,
                    "session_ms":session_ms,"clips":results});
                writeln!(out, "{row}")?;
                eprintln!("slot {slot} {variant} detailed={detailed} matched");
            }
            slot += 1;
        }
    }
    Ok(())
}
