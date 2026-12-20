//! Replay the two adjacent D114 decoder inputs. Keep all speech and logits local.
use super::*;
#[path = "fixed.rs"]
mod fixed;
#[path = "half_head_bench.rs"]
mod half_head_bench;
#[path = "head_windows.rs"]
mod head_windows;
#[path = "host_encode.rs"]
mod host_encode;
#[path = "int8_idle.rs"]
mod int8_idle;
#[path = "int8_stages.rs"]
mod int8_stages;
#[path = "interleaved.rs"]
mod interleaved;
#[path = "prefix_bench.rs"]
mod prefix_bench;
#[path = "quant_bench.rs"]
mod quant_bench;
#[path = "selection_bench.rs"]
mod selection_bench;
use crate::{
    ops::metal::decode_probe::{Probe, Variant},
    sha256,
};
use anyhow::Context;
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

struct Case {
    kind: &'static str,
    audio: Vec<f32>,
    prompt: String,
    answer: String,
    limit: usize,
    first: Vec<f32>,
    ids: Vec<u32>,
    text: String,
    steps: usize,
}

fn capture(session: &mut Session<'_>, pcm: &[i16], expected: &str) -> Result<[Case; 2]> {
    let full = pcm.len() / CHUNK;
    ensure!(
        full == 13 && pcm.len() % CHUNK == 528,
        "need the D114 33 ms tail"
    );
    let events = session.push(&pcm[..(full - 1) * CHUNK])?;
    ensure!(events.len() == full - 1, "missing earlier captions");
    let answer = text::forced(&session.committed).to_owned();
    let interim = session
        .push(&pcm[(full - 1) * CHUNK..])?
        .pop()
        .context("no partial")?;
    let (first, ids) = std::mem::take(&mut session.trace);
    let a = Case {
        kind: "partial",
        audio: session.states.audio.clone(),
        prompt: text::STREAM.into(),
        answer,
        limit: 160,
        first,
        ids,
        text: interim.partial,
        steps: interim.decoder_steps,
    };
    let end = session.finish()?;
    let (first, ids) = std::mem::take(&mut session.trace);
    let b = Case {
        kind: "final",
        audio: session.states.audio.clone(),
        prompt: session.prompt.clone(),
        answer: String::new(),
        limit: session.options.limit,
        first,
        ids,
        text: end.final_text.context("no final")?,
        steps: end.decoder_steps,
    };
    ensure!(
        (a.steps, b.steps) == (14, 35) && sha256(b.text.as_bytes()) == expected,
        "different steps or final caption"
    );
    Ok([a, b])
}

fn replay(
    model: &crate::Model,
    work: &mut crate::Session<'_>,
    probe: &Probe,
    case: &Case,
    variant: Variant,
) -> Result<Value> {
    let mut profile = EventProfile::default();
    probe.start(variant);
    let pred = objc2::rc::autoreleasepool(|_| {
        text::decode(
            model,
            work,
            &case.audio,
            text::Prompt {
                instruction: &case.prompt,
                answer: &case.answer,
                prefix: PrefixPolicy::Off,
            },
            case.limit,
            Some(&mut profile),
        )
    })?;
    ensure!(
        (variant.quantized()
            || (pred.steps == case.steps && pred.ids == case.ids && pred.text == case.text))
            && pred
                .first
                .iter()
                .map(|f| f.to_bits())
                .eq(case.first.iter().map(|f| f.to_bits())),
        "decoder replay diverged on {} with {variant:?}",
        case.kind
    );
    ensure!(
        profile.calls.len() == pred.steps
            && (2..=256).contains(&profile.calls[0].rows)
            && profile.calls[1..].iter().all(|c| c.rows == 1),
        "unexpected decoder layout"
    );
    let samples = probe.finish(pred.steps)?;
    Ok(
        json!({"event":case.kind,"variant":variant,"steps":pred.steps,
        "ids":sha256(&pred.ids.iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>()),
        "text":sha256(pred.text.as_bytes()),"profile":profile,"samples":samples}),
    )
}

#[test]
#[ignore = "D114 speech fixture, authorized BlackBear FP32 weights and Metal 4 counters"]
fn decoder_stages() -> Result<()> {
    benchmark("decode", &[Variant::Control, Variant::Counters], 4)
}

#[test]
#[ignore = "D114 speech fixture, authorized BlackBear FP32 weights and Metal 4"]
fn single_row() -> Result<()> {
    benchmark(
        "gemv",
        &[
            Variant::Control,
            Variant::One,
            Variant::Two,
            Variant::Four,
            Variant::Control,
        ],
        8,
    )
}

#[test]
#[ignore = "D114 speech fixture, authorized BlackBear FP32 weights and Metal 4"]
fn attention() -> Result<()> {
    benchmark(
        "attn",
        &[
            Variant::Control,
            Variant::Ahead4,
            Variant::Ahead8,
            Variant::Ahead16,
            Variant::Control,
        ],
        8,
    )
}

fn fixture() -> Result<(PathBuf, Value, Vec<i16>)> {
    let local = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.local");
    let speech = local.join("ice-speech");
    let raw = fs::read(speech.join("reference.json"))?;
    ensure!(
        sha256(&raw) == "d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763",
        "unexpected D114 reference"
    );
    let card: Value = serde_json::from_slice(&raw)?;
    let row = &card["cases"]["mixed-03"];
    ensure!(row["language"] == "zh", "wrong language");
    let pcm = recording(&local, "mixed-03", row)?;
    Ok((local, card, pcm))
}

fn recording(local: &std::path::Path, name: &str, row: &Value) -> Result<Vec<i16>> {
    let pcm = fs::read(
        local
            .join("ice-speech/audio-check")
            .join(format!("{name}.s16le")),
    )?;
    ensure!(
        row["samples"] == pcm.len() / 2
            && pcm.len().is_multiple_of(2)
            && row["pcm_sha256"] == sha256(&pcm),
        "wrong speech input"
    );
    Ok(pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| i16::from_le_bytes(*v))
        .collect())
}

fn benchmark(tag: &str, order: &[Variant], rounds: usize) -> Result<()> {
    let (local, card, pcm) = fixture()?;
    let row = &card["cases"]["mixed-03"];
    let dir = local.join("d115");
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let mut out = fs::File::create_new(dir.join(format!("{tag}-{stamp}.jsonl")))?;
    let snapshot = Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?;
    let model = Model::metal(
        snapshot,
        false,
        MetalOptions {
            tensor_ops: true,
            split_k: false,
        },
    )?;
    let cases = capture(
        &mut model.session(Options::default(), Mode::Incremental)?,
        &pcm,
        row["text_sha256"].as_str().context("missing reference")?,
    )?;
    eprintln!("{}: {tag}-{stamp}.jsonl", model.backend());
    writeln!(
        out,
        "{}",
        json!({"device":model.backend(),"tensor_ops":true,
            "revision":card["revision"],"pcm":row["pcm_sha256"]})
    )?;
    let mut decoder = model.decoder;
    // Upload once for all subsequent orders. Keep the normal engine's
    // original predictions as the oracle for every independent replay.
    drop(decoder.network);
    let probe = Probe::new(!order.contains(&Variant::Counters))?;
    decoder.network = Box::new(crate::graph::Graph::new(probe.clone(), &decoder.artifact)?);
    let mut work = decoder.session(MAX_CONTEXT, 256)?;
    for &mode in order {
        for case in &cases {
            replay(&decoder, &mut work, &probe, case, mode)?;
        }
    }
    for round in 0..rounds {
        let mut modes = order.to_vec();
        if round % 2 == 1 {
            modes.reverse();
        }
        for (slot, mode) in modes.into_iter().enumerate() {
            for case in &cases {
                let mut result = replay(&decoder, &mut work, &probe, case, mode)?;
                result["round"] = json!(round);
                result["slot"] = json!(slot);
                writeln!(out, "{result}")?;
            }
        }
    }
    Ok(())
}
