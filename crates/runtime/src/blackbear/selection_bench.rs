//! D118. Isolate the wait, read and CPU selection costs at the existing
//! per-command boundary. Persist only timings, counts and digests.
use super::*;
use crate::graph::selection::{Decoder, Policy};
use crate::{HIDDEN, Input, TOKENS, VOCAB};
use std::time::Instant;

fn fixture_model(tensor_ops: bool) -> Result<(PathBuf, Model, [Case; 2])> {
    let (local, card, pcm) = fixture()?;
    let model = Model::metal(
        Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?,
        false,
        MetalOptions {
            tensor_ops,
            split_k: false,
        },
    )?;
    let cases = capture(
        &mut model.session(Options::default(), Mode::Incremental)?,
        &pcm,
        card["cases"]["mixed-03"]["text_sha256"]
            .as_str()
            .context("missing final")?,
    )?;
    let dir = local.join("d118");
    fs::create_dir_all(&dir)?;
    Ok((dir, model, cases))
}

fn report(dir: &std::path::Path, name: &str, model: &Model, tensor_ops: bool) -> Result<fs::File> {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let path = format!("{name}-{stamp}.jsonl");
    let mut file = fs::File::create_new(dir.join(&path))?;
    eprintln!("{} {path}", model.backend());
    let header = json!({"device":model.backend(),"tensor_ops":tensor_ops,
        "revision":serde_json::from_str::<Value>(REFERENCE)?["revision"],
        "vocab":VOCAB,"valid":TOKENS,"fixture":"mixed-03"});
    writeln!(file, "{header}")?;
    Ok(file)
}

fn timings(model: &crate::Model, work: &mut crate::Session<'_>, case: &Case) -> Result<Vec<Value>> {
    let (first, last) = text::token_parts(&model.artifact, &case.prompt, &case.answer)?;
    let mut input = model.artifact.embeddings(&first)?;
    input.extend_from_slice(&case.audio);
    input.extend(model.artifact.embeddings(&last)?);
    let rows = input.len() / HIDDEN;
    ensure!(
        (2..=work.chunk).contains(&rows) && rows + case.steps - 1 <= work.capacity,
        "input shape"
    );
    work.reset();
    let mut data = vec![];
    let mut past = 0;
    let mut next = [0u32];
    for (step, &expected) in case.ids.iter().enumerate() {
        let prefill = step == 0;
        let batch = if prefill {
            Input::Embeddings(&input)
        } else {
            Input::Ids(&next)
        };
        let mut window = None;
        let begin = Instant::now();
        let (scores, t) = objc2::rc::autoreleasepool(|_| {
            work.work
                .step_with_window(batch, past, true, Some(&mut window))
        })?;
        let copied = Instant::now();
        ensure!(
            scores.len() == VOCAB && scores.iter().all(|v| v.is_finite()),
            "bad logits"
        );
        let valid = Instant::now();
        let id = text::select(&scores);
        let picked = Instant::now();
        ensure!(
            id == expected
                && (t.tensor_dispatches > 0) == prefill
                && t.split_attention_calls == 0
                && t.prefetch_calls == 0
                && t.int8_mlp_calls == 0,
            "wrong ID or dispatch"
        );
        if prefill {
            ensure!(
                scores[..TOKENS]
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(case.first.iter().map(|v| v.to_bits())),
                "different first scores"
            );
        }
        let w = window.context("missing command timestamps")?;
        let ms = |end: Instant, start| end.duration_since(start).as_secs_f64() * 1e3;
        data.push(json!({"rows":if prefill {rows} else {1}, "wall_ms":ms(picked,begin),
            "encode_ms":t.encode_ms,"wait_ms":t.wait_ms,"gpu_ms":t.gpu_ms,
            "window":w,"read_ms":w.read_ms,"finite_ms":ms(valid,copied),"select_ms":ms(picked,valid)}));
        next[0] = id;
        past += if prefill { rows } else { 1 };
    }
    Ok(data)
}

#[test]
#[ignore = "authorized BlackBear FP32, D114 mixed-03 and Metal 4"]
fn host_costs() -> Result<()> {
    let (dir, model, cases) = fixture_model(true)?;
    let mut out = report(&dir, "host", &model, true)?;
    let mut work = model.decoder.session(MAX_CONTEXT, 256)?;
    for case in &cases {
        timings(&model.decoder, &mut work, case)?;
    }
    for round in 0..8 {
        for slot in 0..2 {
            let case = &cases[slot ^ (round % 2)];
            let calls = timings(&model.decoder, &mut work, case)?;
            let row = json!({"event":case.kind,"round":round,"calls":calls});
            writeln!(out, "{row}")?;
        }
    }
    Ok(())
}

const CONTROL: Policy = Policy {
    gpu: false,
    ahead: false,
};
const GPU: Policy = Policy {
    gpu: true,
    ahead: false,
};
const AHEAD: Policy = Policy {
    gpu: false,
    ahead: true,
};
const BOTH: Policy = Policy {
    gpu: true,
    ahead: true,
};

fn replay_selection(
    artifact: &crate::Artifact,
    decoder: &mut Decoder<'_>,
    case: &Case,
    policy: Policy,
    verify: bool,
    limit: usize,
) -> Result<Value> {
    let start = Instant::now();
    let (first, last) = text::token_parts(artifact, &case.prompt, &case.answer)?;
    let mut input = artifact.embeddings(&first)?;
    input.extend_from_slice(&case.audio);
    input.extend(artifact.embeddings(&last)?);
    let mut ids = vec![];
    let mut generated = vec![];
    let stats = objc2::rc::autoreleasepool(|_| {
        decoder.generate(
            &input,
            limit,
            policy,
            verify.then_some(case.first.as_slice()),
            |id| {
                ids.push(id);
                text::stop(&mut generated, id)
            },
        )
    })?;
    let decoded = format!("{}{}", case.answer, artifact.decode(&generated, true)?)
        .trim()
        .to_owned();
    let wall_ms = start.elapsed().as_secs_f64() * 1e3;
    let steps = ids.len();
    ensure!(
        ids == case.ids[..case.steps.min(limit)] && (limit < case.steps || decoded == case.text),
        "changed IDs or caption on {} {policy:?}",
        case.kind
    );
    ensure!(
        stats.commits == steps
            && stats.picks == usize::from(policy.gpu) * steps
            && stats.prepared == usize::from(policy.ahead) * steps.min(limit - 1)
            && stats.discarded == usize::from(policy.ahead && steps < limit),
        "unexpected submissions or discarded commands"
    );
    Ok(
        json!({"event":case.kind,"policy":policy,"steps":steps,"stats":stats,
        "wall_ms":wall_ms,"ids":sha256(&ids.iter().flat_map(|id|id.to_le_bytes()).collect::<Vec<_>>()),
        "text":sha256(decoded.as_bytes())}),
    )
}

fn screen(tensor_ops: bool) -> Result<()> {
    let (dir, model, cases) = fixture_model(tensor_ops)?;
    let mut out = report(
        &dir,
        if tensor_ops {
            "screen-m4"
        } else {
            "screen-metal"
        },
        &model,
        tensor_ops,
    )?;
    let artifact = model.decoder.artifact;
    drop(model.decoder.network);
    let graph =
        crate::graph::Graph::new(crate::ops::metal::Metal::selection(tensor_ops)?, &artifact)?;
    let mut decoder = graph.selector()?;
    // The shadow pass reads all logits and cross-checks CPU and GPU at every
    // step. Timed passes only read the selected ID in the two GPU variants.
    for policy in [CONTROL, GPU, AHEAD, BOTH] {
        for case in &cases {
            for limit in [1, 3, case.limit] {
                replay_selection(&artifact, &mut decoder, case, policy, true, limit)?;
            }
        }
    }
    for round in 0..4 {
        for offset in 0..3 {
            let kind = (round + offset) % 3;
            let test = [GPU, AHEAD, BOTH][kind];
            for (slot, policy) in [CONTROL, test, test, CONTROL].into_iter().enumerate() {
                for case in &cases {
                    let mut record =
                        replay_selection(&artifact, &mut decoder, case, policy, false, case.limit)?;
                    record["round"] = json!(round);
                    record["kind"] = json!(kind);
                    record["slot"] = json!(slot);
                    writeln!(out, "{record}")?;
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "D114 mixed-03, authorized BlackBear FP32 and Metal 4"]
fn tensor_ops() -> Result<()> {
    screen(true)
}

#[test]
#[ignore = "D114 mixed-03, authorized BlackBear FP32 and Metal"]
fn metal() -> Result<()> {
    screen(false)
}

// Independently select every token on a second graph using the full
// FP32 inputs captured at the ordinary streaming decoder boundary. The
// shadow comparison and second model make this a correctness test only.
fn corpus(tensor_ops: bool) -> Result<()> {
    let (local, card, _) = fixture()?;
    let model = Model::metal(
        Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?,
        false,
        MetalOptions {
            tensor_ops,
            split_k: false,
        },
    )?;
    let artifact = &model.decoder.artifact;
    let graph =
        crate::graph::Graph::new(crate::ops::metal::Metal::selection(tensor_ops)?, artifact)?;
    let mut decoder = graph.selector()?;
    let make = |language: &str| {
        model.session(
            Options {
                language: language.into(),
                ..Default::default()
            },
            Mode::Incremental,
        )
    };
    let (mut zh, mut nan) = (make("zh")?, make("nan")?);
    let cases = card["cases"].as_object().context("missing cases")?;
    let (mut events, mut steps, mut discarded) = (0, 0, 0);
    for (name, row) in cases {
        let pcm = recording(&local, name, row)?;
        let session = match row["language"].as_str() {
            Some("zh") => &mut zh,
            Some("nan") => &mut nan,
            _ => anyhow::bail!("wrong language"),
        };
        session.reset();
        session.set_profiling(true);
        let (chunks, tail) = pcm.as_chunks::<CHUNK>();
        let (mut committed, mut prev) = (String::new(), String::new());
        for index in 0..=chunks.len() {
            let (event, answer, limit) = if let Some(packet) = chunks.get(index) {
                let mut partials = session.push(packet)?;
                ensure!(partials.len() == 1, "missing partial");
                (partials.pop().unwrap(), text::forced(&committed), 160)
            } else {
                ensure!(session.push(tail)?.is_empty(), "unexpected partial");
                (session.finish()?, "", session.options.limit)
            };
            let (first, expected) = &session.trace;
            let input = &session.last_profile().context("missing input")?.input;
            let mut generated = vec![];
            let mut ids = vec![];
            let stats = objc2::rc::autoreleasepool(|_| {
                decoder.generate(input, limit, BOTH, Some(first), |id| {
                    ids.push(id);
                    text::stop(&mut generated, id)
                })
            })?;
            ensure!(
                ids == *expected
                    && ids.len() == event.decoder_steps
                    && event.sequence == index
                    && stats.commits == ids.len()
                    && stats.picks == ids.len()
                    && stats.discarded == usize::from(ids.len() < limit)
                    && stats.prepared == ids.len().min(limit - 1),
                "steps or ID mismatch {name} {index}"
            );
            let mut decoded = format!("{answer}{}", artifact.decode(&generated, true)?)
                .trim()
                .to_owned();
            if index == chunks.len() {
                ensure!(
                    event.final_text.as_ref() == Some(&decoded)
                        && event.committed == decoded
                        && row["text_sha256"] == sha256(decoded.as_bytes()),
                    "wrong final {name}"
                );
            } else {
                if text::drift(&session.options.language, &decoded) {
                    decoded.clear();
                }
                committed = text::agree(&committed, &prev, &decoded);
                ensure!(
                    event.final_text.is_none()
                        && event.partial == decoded
                        && event.committed == committed,
                    "wrong partial {name} {index}"
                );
                prev = decoded;
            }
            events += 1;
            steps += stats.commits;
            discarded += stats.discarded;
        }
    }
    eprintln!(
        "{} tensor_ops={tensor_ops} clips={} events={events} steps={steps} discarded={discarded}",
        model.backend(),
        cases.len()
    );
    ensure!(
        (cases.len(), events, steps) == (30, 240, 2009),
        "wrong workload"
    );
    Ok(())
}

#[test]
#[ignore = "D114 corpus, authorized BlackBear FP32 and Metal 4"]
fn corpus_tensor_ops() -> Result<()> {
    corpus(true)
}

#[test]
#[ignore = "D114 corpus, authorized BlackBear FP32 and Metal"]
fn corpus_metal() -> Result<()> {
    corpus(false)
}
