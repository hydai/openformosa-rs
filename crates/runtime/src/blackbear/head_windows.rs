//! D124. Observe blocking commands on the same INT8 graph. Keep the
//! decoder's inputs, raw scores and generated IDs in memory only.
use super::{
    half_head_bench::{Candidate, baseline, signature},
    *,
};
use crate::ops::metal::{HeadProbe, Metal, ProbeMode};
use std::{
    rc::Rc,
    time::{Duration, Instant},
};

const TAIL: &str = "mixed-04";
const MATRIX_BYTES: usize = 2 * crate::HIDDEN * crate::VOCAB;

pub(super) fn model(snapshot: Snapshot, packed: bool) -> Result<(Model, Rc<HeadProbe>)> {
    load(snapshot, if packed { Extra::Head } else { Extra::None })
}

pub(super) enum Extra {
    None,
    Head,
    Attention,
}

pub(super) fn load(snapshot: Snapshot, extra: Extra) -> Result<(Model, Rc<HeadProbe>)> {
    // Attach the observer to the decoder only, after all weight uploads.
    let acoustic = Metal::flash(true)?;
    let start = Instant::now();
    let engine = Metal::blackbear_int8(true)?;
    let compile_ms = start.elapsed().as_secs_f64() * 1e3;
    ensure!(engine.name() == acoustic.name(), "different Metal devices");
    let backend = format!("metal:{}", engine.name());
    let mut graph = crate::graph::Graph::new(engine, &snapshot.decoder)?;
    graph.pack_int8()?;
    match extra {
        Extra::Head => graph.pack_half_head()?,
        Extra::Attention => graph.pack_half_attention()?,
        Extra::None => (),
    }
    let probe = graph.trace_head();
    ensure!(
        probe.packed_bytes == usize::from(matches!(extra, Extra::Head)) * MATRIX_BYTES
            && probe.attention_bytes
                == usize::from(matches!(extra, Extra::Attention)) * 297 * 1024 * 1024,
        "unexpected FP16 allocation"
    );
    let decoder = crate::Model {
        artifact: snapshot.decoder,
        network: Box::new(graph),
        backend,
        compile_ms,
        fallback: None,
    };
    let (net, tables) = Graph::new(acoustic, &snapshot.acoustic)?;
    Ok((
        Model {
            net: Box::new(net),
            decoder,
            tables,
            frontend: snapshot.acoustic.frontend()?,
            prefix: PrefixPolicy::Off,
            fallback: None,
        },
        probe,
    ))
}

pub(super) fn replay(
    session: &mut Session<'_>,
    probe: &HeadProbe,
    pcm: &[i16],
    reference: &Value,
    paced: bool,
) -> Result<Vec<Value>> {
    let (packets, tail) = pcm.as_chunks::<CHUNK>();
    let steps = packets.len() + usize::from(!tail.is_empty());
    let expected = reference["events"]
        .as_array()
        .context("missing D117 events")?;
    ensure!(
        steps > 0
            && steps <= expected.len()
            && probe.windows.borrow().is_empty()
            && probe.encodes.borrow().is_empty(),
        "bad clip"
    );
    let mode = probe.mode.get();
    session.reset();
    session.set_profiling(true);
    let mut frames = Vec::with_capacity(steps);
    let clock = Instant::now();
    for (i, packet) in pcm.chunks(CHUNK).enumerate() {
        let due_ns = ((i + 1) * CHUNK).min(pcm.len()) as u64 * 62500;
        if paced {
            std::thread::sleep(
                (clock + Duration::from_nanos(due_ns)).saturating_duration_since(Instant::now()),
            );
        }
        let start_ns = clock.elapsed().as_nanos() as u64;
        let mut events = session.push(packet)?;
        let event = if i == packets.len() {
            ensure!(events.is_empty(), "unexpected partial");
            session.finish()?
        } else {
            ensure!(events.len() == 1, "missing partial");
            events.pop().unwrap()
        };
        let end_ns = clock.elapsed().as_nanos() as u64;
        // Avoid hashing, serialization or I/O in the gap before the 1 ms tail.
        frames.push((
            due_ns,
            start_ns,
            end_ns,
            event,
            session.last_reused_rows(),
            std::mem::take(session.profile.as_deref_mut().unwrap()),
            std::mem::take(&mut session.trace),
            probe.windows.take(),
            probe.encodes.take(),
        ));
    }
    let mut records = Vec::with_capacity(steps);
    for (i, (due, start, end, event, reused, profile, trace, windows, marks)) in
        frames.into_iter().enumerate()
    {
        let sig = signature(
            &event,
            &profile,
            &trace,
            reused,
            probe.use_half.get().then_some(Candidate::Head),
        )?;
        ensure!(
            event.sequence == i
                && windows.len() == event.decoder_steps * usize::from(mode != ProbeMode::Plain)
                && marks.len() == event.decoder_steps * usize::from(mode == ProbeMode::Layers)
                && expected[i]["prefill"]["rows"] == profile.calls[0].rows,
            "layout at {i}"
        );
        for (key, value) in sig.as_object().unwrap() {
            ensure!(expected[i][key] == *value, "changed {key} at {i}");
        }
        let mut row = json!({"index":i,"due_ns":due,"start_ns":start,"end_ns":end,
            "signature":sig,"int8_calls":event.decoder_timing.int8_mlp_calls,
            "head_calls":event.decoder_timing.half_head_calls,
            "decoder":event.decoder_timing,"profile":profile,"windows":windows});
        if mode != ProbeMode::Windows {
            row["attention_calls"] = json!(event.decoder_timing.half_attention_calls);
            row["encode_marks_ms"] = json!(marks);
        }
        records.push(row);
    }
    Ok(records)
}

// Check the original window-only path without a full paced D124 replay.
#[test]
#[ignore = "D117 full prefill, authorized BlackBear FP32 and Metal 4"]
fn head_switch() -> Result<()> {
    let (local, card, pcm) = fixture()?;
    let (_, reference, _) = baseline(&card)?;
    let snapshot = Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?;
    let (model, probe) = model(snapshot, true)?;
    let mut session = model.session(Options::default(), Mode::Incremental)?;
    for half in [false, true, false] {
        probe.use_half.set(half);
        let frames = replay(
            &mut session,
            &probe,
            &pcm[..2 * CHUNK],
            &reference["mixed-03"],
            false,
        )?;
        ensure!(
            frames.iter().all(|e| e.get("encode_marks_ms").is_none()
                && e.get("attention_calls").is_none()
                && e["windows"].as_array().is_some_and(|w| w.len() > 1)
                && (e["head_calls"] != 0) == half),
            "changed D124 window records"
        );
    }
    Ok(())
}

#[test]
#[ignore = "D117 full prefill, D121 positions, authorized BlackBear FP32 and Metal 4, run alone"]
fn paced() -> Result<()> {
    let (local, card, _) = fixture()?;
    let positions = int8_stages::positions()?;
    let targets = int8_stages::targets(&card, &positions)?;
    ensure!(
        positions.len() == 17 && targets.len() == 8 && targets.contains_key(TAIL),
        "expected D121 positions"
    );
    let (header, reference, checksum) = baseline(&card)?;
    let mut clips = Vec::new();
    for (name, indices) in targets {
        let row = &card["cases"][&name];
        ensure!(row["language"] == "zh", "wrong language");
        let mut pcm = recording(&local, &name, row)?;
        if name == TAIL {
            ensure!(pcm.len() == 12 * CHUNK + 16, "expected 1 ms tail");
        } else {
            pcm.truncate((indices.last().unwrap() + 1) * CHUNK);
        }
        clips.push((name, pcm));
    }
    // Each block owns exactly one model. Both directions compare B to C
    // on the same buffers, and A never coexists with the extra matrix.
    let order = match std::env::var("BLACKBEAR_HEAD_ORDER")?.as_str() {
        "A" => ["A", "CBBC", "A"],
        "B" => ["BC", "AA", "CB"],
        _ => anyhow::bail!("BLACKBEAR_HEAD_ORDER must be A or B"),
    };
    let dir = local.join("d124");
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let file = format!("windows-{}-{stamp}.jsonl", &order[0][..1]);
    let mut out = fs::File::create_new(dir.join(&file))?;
    eprintln!("{file}");
    let meta = json!({"device":header["device"],"source":card["source"],"revision":card["revision"],
        "tensor_ops":true,"int8_mlp":true,"baseline":checksum,"positions":positions,"order":order});
    writeln!(out, "{meta}")?;
    let mut slot = 0;
    for (load, block) in order.into_iter().enumerate() {
        let start = Instant::now();
        let snapshot = Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?;
        let verify_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let (model, probe) = model(snapshot, !block.contains('A'))?;
        let model_ms = start.elapsed().as_secs_f64() * 1e3;
        ensure!(header["device"] == model.backend(), "different device");
        let start = Instant::now();
        let mut session = model.session(Options::default(), Mode::Incremental)?;
        let session_ms = start.elapsed().as_secs_f64() * 1e3;
        for variant in block.chars() {
            ensure!(
                (variant == 'A') == (probe.packed_bytes == 0),
                "wrong resident weights"
            );
            probe.use_half.set(variant == 'B');
            let (first, pcm) = &clips[0];
            // Exercise one real packet sequence, including single-token commands.
            let warm = replay(&mut session, &probe, pcm, &reference[first], false)?;
            ensure!(warm.iter().any(|e| e["int8_calls"] != 0), "no token warmup");
            drop(warm);
            eprintln!("slot {slot} {variant} warmed up");
            let mut results = Vec::new();
            for (name, pcm) in &clips {
                let events = replay(&mut session, &probe, pcm, &reference[name], true)
                    .with_context(|| format!("slot {slot} {variant} {name}"))?;
                results.push(json!({"name":name,"events":events}));
            }
            let row = json!({"slot":slot,"load":load,"variant":variant,"packed_bytes":probe.packed_bytes,
                "verify_ms":verify_ms,"model_ms":model_ms,"session_ms":session_ms,"clips":results});
            writeln!(out, "{row}")?;
            eprintln!("slot {slot} {variant} matched");
            slot += 1;
        }
    }
    Ok(())
}
