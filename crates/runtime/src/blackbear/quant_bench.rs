//! D116. Natural greedy decoding on the D115 inputs, with no saved raw logits,
//! audio or token sequences. Keep quality failures in the report.
use super::*;
use std::{path::Path, time::Instant};

fn footprint() -> Result<usize> {
    let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: proc_pid_rusage writes the requested v4 structure on success.
    ensure!(
        unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                info.as_mut_ptr().cast(),
            )
        } == 0,
        "cannot measure process memory"
    );
    // SAFETY: the call above succeeded and initialized the entire structure.
    Ok(unsafe { info.assume_init().ri_phys_footprint } as usize)
}

fn fixed(
    model: &crate::Model,
    probe: &Probe,
    cases: &[Case; 2],
    candidate: Variant,
    out: &mut fs::File,
) -> Result<()> {
    let mut work = model.session(MAX_CONTEXT, 256)?;
    for variant in [Variant::Control, candidate] {
        for case in cases {
            replay(model, &mut work, probe, case, variant)?;
        }
    }
    for round in 0..4 {
        for (slot, variant) in [Variant::Control, candidate, candidate, Variant::Control]
            .into_iter()
            .enumerate()
        {
            for case in cases {
                let trial = replay(model, &mut work, probe, case, variant)?;
                let p = &trial["profile"];
                let gpu_ms: f64 = p["calls"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .skip(1)
                    .map(|item| item["gpu_ms"].as_f64().unwrap())
                    .sum();
                let record = json!({"round":round,"slot":slot,"variant":variant,"event":case.kind,
                    "steps":trial["steps"],"ids":trial["ids"],"text":trial["text"],
                    "decoder_ms":p["decoder_ms"],"token_gpu_ms":gpu_ms});
                writeln!(out, "{record}")?;
            }
        }
    }
    Ok(())
}

fn digest(values: impl Iterator<Item = [u8; 4]>) -> String {
    sha256(&values.flatten().collect::<Vec<_>>())
}

fn clip(
    session: &mut Session<'_>,
    probe: &Probe,
    variant: Variant,
    pcm: &[i16],
) -> Result<Vec<Value>> {
    session.reset();
    let mut events = vec![];
    let (chunks, tail) = pcm.as_chunks::<CHUNK>();
    for index in 0..=chunks.len() {
        probe.start(variant);
        let start = Instant::now();
        let event = if let Some(packet) = chunks.get(index) {
            let mut partials = session.push(packet)?;
            ensure!(partials.len() == 1, "missing partial");
            partials.pop().unwrap()
        } else {
            ensure!(session.push(tail)?.is_empty(), "unexpected partial");
            session.finish()?
        };
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let steps = event.decoder_steps;
        probe.finish(steps)?;
        let (first, ids) = &session.trace;
        ensure!(
            event.sequence == index
                && !first.is_empty()
                && steps == ids.len()
                && event.encoder_timing.tensor_dispatches > 0
                && event.decoder_timing.tensor_dispatches > 0,
            "wrong dispatch, event or trace"
        );
        events.push(json!({"steps":steps,"rows":event.audio_rows,"host_ms":ms,
            "first":digest(first.iter().map(|f| f.to_le_bytes())),
            "ids":digest(ids.iter().map(|id| id.to_le_bytes())),
            "partial":sha256(event.partial.as_bytes()),"committed":sha256(event.committed.as_bytes()),
            "final":event.final_text.is_some()}));
    }
    Ok(events)
}

fn corpus(
    model: &Model,
    probe: &Probe,
    card: &Value,
    local: &Path,
    candidate: Variant,
    out: &mut fs::File,
) -> Result<()> {
    let make = |language: &str| {
        model.session(
            Options {
                language: language.into(),
                ..Default::default()
            },
            Mode::Incremental,
        )
    };
    let mut zh = make("zh")?;
    let mut nan = make("nan")?;
    let cases = card["cases"].as_object().context("missing corpus")?;
    ensure!(cases.len() == 30, "need the D114 corpus");
    for (slot, (name, row)) in cases.iter().enumerate() {
        let bytes = fs::read(
            local
                .join("ice-speech/audio-check")
                .join(format!("{name}.s16le")),
        )?;
        ensure!(
            row["pcm_sha256"] == sha256(&bytes)
                && row["samples"] == bytes.len() / 2
                && bytes.len().is_multiple_of(2),
            "wrong audio"
        );
        let pcm: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| i16::from_le_bytes(*v))
            .collect();
        let session = match row["language"].as_str() {
            Some("zh") => &mut zh,
            Some("nan") => &mut nan,
            _ => anyhow::bail!("wrong language"),
        };
        let mut order = [Variant::Control, candidate];
        if slot % 2 == 1 {
            order.reverse();
        }
        for variant in order {
            let events = clip(session, probe, variant, &pcm)?;
            let ok = events.last().context("no events")?["committed"] == row["text_sha256"];
            ensure!(
                variant == candidate || ok,
                "FP32 reference mismatch for {name}"
            );
            let record = json!({"variant":variant,"name":name,"ok":ok,"events":events,"memory_bytes":footprint()?});
            writeln!(out, "{record}")?;
        }
    }
    Ok(())
}

fn experiment(candidate: Variant, group: usize) -> Result<()> {
    let (local, card, pcm) = fixture()?;
    let dir = local.join("d116");
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let name = format!("mlp-{candidate:?}-{group}-{stamp}.jsonl");
    let mut out = fs::File::create_new(dir.join(&name))?;
    let mut model = Model::metal(
        Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?,
        false,
        MetalOptions {
            tensor_ops: true,
            split_k: false,
        },
    )?;
    let cases = capture(
        &mut model.session(Options::default(), Mode::Incremental)?,
        &pcm,
        card["cases"]["mixed-03"]["text_sha256"]
            .as_str()
            .context("missing reference")?,
    )?;
    eprintln!("{}: {name}", model.backend());
    drop(model.decoder.network);
    let probe = Probe::quant_probe()?;
    let graph = crate::graph::Graph::new(probe.clone(), &model.decoder.artifact)?;
    let before = footprint()?;
    let pack =
        objc2::rc::autoreleasepool(|_| probe.pack_mlp(graph.mlp_weights(), group, candidate))?;
    let after = footprint()?;
    let expansion = objc2::rc::autoreleasepool(|_| probe.expansion_times())?;
    model.decoder.network = Box::new(graph);
    let header = json!({"device":model.backend(),"tensor_ops":true,"revision":card["revision"],
        "before_bytes":before,"after_bytes":after,"pack":pack,"expand_gpu_ms":expansion});
    writeln!(out, "{header}")?;
    fixed(&model.decoder, &probe, &cases, candidate, &mut out)?;
    corpus(&model, &probe, &card, &local, candidate, &mut out)
}

#[test]
#[ignore = "D114 local speech, authorized BlackBear FP32 and Metal 4"]
fn group128() -> Result<()> {
    experiment(Variant::Int8, 128)
}

#[test]
#[ignore = "D114 local speech, authorized BlackBear FP32 and Metal 4"]
fn group32() -> Result<()> {
    experiment(Variant::Int8, 32)
}

#[test]
#[ignore = "D114 local speech, authorized BlackBear FP32 and Metal 4"]
fn int4_group32() -> Result<()> {
    experiment(Variant::Int4, 32)
}
