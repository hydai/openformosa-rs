//! D117. Inspect the inputs used by real incremental events, including the
//! last partial and the replacement final. Persist only counts and digests.
use super::*;
use crate::HIDDEN;
use std::time::Instant;

fn common_rows(a: &[f32], b: &[f32]) -> usize {
    assert!(a.len().is_multiple_of(HIDDEN) && b.len().is_multiple_of(HIDDEN));
    a.iter()
        .zip(b)
        .take_while(|(x, y)| x.to_bits() == y.to_bits())
        .count()
        / HIDDEN
}

#[test]
fn whole_rows_only() {
    let a = vec![0.; 3 * HIDDEN];
    let mut b = a.clone();
    assert_eq!(common_rows(&a, &b[..HIDDEN]), 1);
    b[2 * HIDDEN - 1] = -0.;
    assert_eq!(common_rows(&a, &b), 1);
    assert_eq!(common_rows(&[], &a), 0);
}

fn digest<T: Copy>(values: &[T], bytes: fn(T) -> [u8; 4]) -> String {
    sha256(&values.iter().copied().flat_map(bytes).collect::<Vec<_>>())
}

fn clip(session: &mut Session<'_>, pcm: &[i16]) -> Result<Vec<Value>> {
    session.reset();
    session.set_profiling(true);
    let (chunks, tail) = pcm.as_chunks::<CHUNK>();
    let mut events = vec![];
    let mut previous = Vec::new();
    let mut previous_audio = 0;
    let mut previous_prompt = 0;
    for index in 0..=chunks.len() {
        let eof = index == chunks.len();
        let (prompt, answer) = if eof {
            (session.prompt.as_str(), "")
        } else {
            (text::STREAM, text::forced(&session.committed))
        };
        let artifact = &session.model.decoder.artifact;
        let (first, last) = text::token_parts(artifact, prompt, answer)?;
        let prompt_rows = first.len();
        let start = Instant::now();
        let event = if let Some(packet) = chunks.get(index) {
            let mut partials = session.push(packet)?;
            ensure!(partials.len() == 1, "expected one partial");
            partials.pop().unwrap()
        } else {
            ensure!(session.push(tail)?.is_empty(), "unexpected partial");
            session.finish()?
        };
        let host_ms = start.elapsed().as_secs_f64() * 1e3;
        let profile = session.last_profile().context("no profile")?;
        let input = &profile.input;
        let rows = input.len() / HIDDEN;
        let audio_end = prompt_rows + event.audio_rows;
        let common = common_rows(&previous, input);
        let shared_audio = common_rows(
            &previous[previous_prompt * HIDDEN..(previous_prompt + previous_audio) * HIDDEN],
            &input[prompt_rows * HIDDEN..audio_end * HIDDEN],
        );
        let (scores, ids) = &session.trace;
        ensure!(
            event.sequence == index
                && event.final_text.is_some() == eof
                && !scores.is_empty()
                && ids.len() == event.decoder_steps
                && rows == audio_end + last.len()
                && event.decoder_steps == profile.calls.len()
                && profile.calls[1..].iter().all(|c| c.rows == 1)
                && event.decoder_timing.int8_mlp_calls == 0
                && event.decoder_timing.prefetch_calls == 0
                && event.decoder_timing.split_attention_calls == 0,
            "unexpected input, dispatches or event"
        );
        let prefill = &profile.calls[0];
        let reused = session.last_reused_rows();
        ensure!(
            reused
                == if session.model.reuse_prefix && !eof {
                    common
                } else {
                    0
                }
                && prefill.rows + reused == rows,
            "wrong prefix length on event {index}"
        );
        events.push(json!({
            "reused":reused,
            "final":eof, "steps":event.decoder_steps, "rows":event.audio_rows,
            "prompt":prompt_rows, "suffix":last.len(), "common":common, "shared_audio":shared_audio,
            "input":digest(input, f32::to_le_bytes), "first":digest(scores, f32::to_le_bytes),
            "ids":digest(ids,u32::to_le_bytes), "partial":sha256(event.partial.as_bytes()),
            "committed":sha256(event.committed.as_bytes()), "prefill":prefill,
            "host_ms":host_ms, "decoder_ms":profile.decoder_ms, "first_id_ms":profile.first_id_ms,
            "encoder_tensor":event.encoder_timing.tensor_dispatches,
            "decoder_tensor":event.decoder_timing.tensor_dispatches
        }));
        previous.clone_from(input);
        previous_prompt = prompt_rows;
        previous_audio = event.audio_rows;
    }
    Ok(events)
}

fn experiment(tensor_ops: bool, reuse: bool) -> Result<()> {
    let (local, card, _) = fixture()?;
    let dir = local.join("d117");
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let tag = if tensor_ops { "m4" } else { "metal" };
    let name = format!("prefix-{tag}-{reuse}-{stamp}.jsonl");
    let mut out = fs::File::create_new(dir.join(&name))?;
    let start = Instant::now();
    let snapshot = Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?;
    let model = if reuse {
        Model::metal_prefix(snapshot, tensor_ops)?
    } else {
        Model::metal(
            snapshot,
            false,
            MetalOptions {
                tensor_ops,
                split_k: false,
            },
        )?
    };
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
    let setup_ms = start.elapsed().as_secs_f64() * 1e3;
    eprintln!("{}: {name}", model.backend());
    let header = json!({"revision":card["revision"],"device":model.backend(),
        "tensor_ops":tensor_ops,"setup_ms":setup_ms,"reuse_prefix":reuse});
    writeln!(out, "{header}")?;
    let cases = card["cases"].as_object().context("missing cases")?;
    ensure!(cases.len() == 30, "need the D114 corpus");
    for (name, row) in cases {
        let pcm = recording(&local, name, row)?;
        let session = match row["language"].as_str() {
            Some("zh") => &mut zh,
            Some("nan") => &mut nan,
            _ => anyhow::bail!("wrong language"),
        };
        let events = clip(session, &pcm)?;
        let ok = events.last().context("no events")?["committed"] == row["text_sha256"];
        let record = json!({"name":name,"ok":ok,"events":events});
        writeln!(out, "{record}")?;
        ensure!(ok, "changed final caption {name}");
    }
    Ok(())
}

#[test]
#[ignore = "D114 local speech, authorized BlackBear FP32 and Metal 4"]
fn tensor() -> Result<()> {
    experiment(true, false)
}

#[test]
#[ignore = "D114 local speech, authorized BlackBear FP32 and Metal 4"]
fn tensor_prefix() -> Result<()> {
    experiment(true, true)
}

#[test]
#[ignore = "D114 local speech, authorized BlackBear FP32 and Metal"]
fn metal() -> Result<()> {
    experiment(false, false)
}

#[test]
#[ignore = "D114 local speech, authorized BlackBear FP32 and Metal"]
fn metal_prefix() -> Result<()> {
    experiment(false, true)
}

#[test]
#[ignore = "authorized BlackBear FP32 and Metal 4"]
fn checkpoint_state() -> Result<()> {
    // Include multiple partials per push and cross the 256-row prefill chunk.
    // Do not derive a checkpoint from generated text.
    let local = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.local");
    for tensor_ops in [false, true] {
        let model = Model::metal_prefix(
            Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?,
            tensor_ops,
        )?;
        let mut baseline = model.decoder.session(MAX_CONTEXT, 256)?;
        let mut session = model.session(
            Options {
                limit: 3,
                ..Default::default()
            },
            Mode::Incremental,
        )?;
        let packet = (0..CHUNK)
            .map(|i| ((i * 751) % 4096) as i16 - 2048)
            .collect::<Vec<_>>();
        let header = text::token_parts(&model.decoder.artifact, text::STREAM, "")?
            .0
            .len();
        session.set_profiling(true);
        let mut neighbor = model.session(
            Options {
                limit: 1,
                ..Default::default()
            },
            Mode::Incremental,
        )?;
        let mut prior = 0;
        for i in 1..=CAPACITY / CHUNK {
            if matches!(i, 2 | 31) {
                neighbor.push(&[0; CHUNK])?;
                ensure!(
                    neighbor.last_reused_rows() == if i == 2 { 0 } else { header + 8 },
                    "shared checkpoint between streams"
                );
            }
            let e = session.push(&packet)?.pop().context("missing event")?;
            let end = header + e.audio_rows;
            ensure!(
                session.last_reused_rows() == prior,
                "unexpected resume at {i}"
            );
            prior = end;
            let input = &session.last_profile().unwrap().input;
            // Independently recompute all rows up to, but excluding, the assistant marker.
            baseline.reset();
            baseline.push_embeddings(&input[..end * HIDDEN])?;
            let expected = baseline.work.state_bits(end, false);
            let actual = session.lm.work.state_bits(end, true);
            ensure!(
                expected.len() == 58 && actual.len() == 58,
                "incomplete state"
            );
            for (j, (a, b)) in expected.iter().zip(&actual).enumerate() {
                ensure!(
                    a == b,
                    "different state at update {i}, layer {}, buffer {}",
                    j / 2,
                    j % 2
                );
            }
            if matches!(i, 1 | 2 | 29 | 30 | 31 | 46) {
                baseline.reset();
                let first = baseline.push_embeddings(input)?;
                ensure!(
                    first[..crate::TOKENS]
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(session.trace.0.iter().map(|x| x.to_bits())),
                    "different score bits at update {i}"
                );
            }
        }
        ensure!(prior > 256, "missing chunk boundary");
        session.cancel()?;
        ensure!(session.push(&packet).is_err(), "push after cancel");
        session.reset();
        ensure!(session.last_reused_rows() == 0, "stale reset");
        ensure!(
            session.push(&packet.repeat(2))?.len() == 2 && session.last_reused_rows() == header + 8,
            "two packets"
        );
        session.finish()?;
        ensure!(session.last_reused_rows() == 0, "reused final");
        let mut replay = model.session(
            Options {
                limit: 1,
                ..Default::default()
            },
            Mode::Replay,
        )?;
        ensure!(
            replay.push(&packet.repeat(2))?.len() == 2 && replay.last_reused_rows() == 0,
            "replay reused a checkpoint"
        );
        eprintln!(
            "tensor_ops={tensor_ops}: {} prefix states verified",
            CAPACITY / CHUNK
        );
    }
    Ok(())
}

#[test]
#[ignore = "D114 mixed-03, authorized BlackBear FP32 and Metal 4"]
fn first_id() -> Result<()> {
    let (local, card, pcm) = fixture()?;
    let dir = local.join("d117");
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let mut out = fs::File::create_new(dir.join(format!("first-{stamp}.jsonl")))?;
    eprintln!("first-{stamp}.jsonl");
    for tensor_ops in [false, true] {
        let model = Model::metal(
            Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?,
            false,
            MetalOptions {
                tensor_ops,
                split_k: false,
            },
        )?;
        let mut stream = model.session(Options::default(), Mode::Incremental)?;
        let mut cases = vec![];
        let (packets, tail) = pcm.as_chunks::<CHUNK>();
        ensure!(tail.len() == 528, "expected the D115 33 ms tail");
        for packet in packets {
            // Preserve the actual forced answer. A limit of one in the
            // diagnostic must not feed a truncated answer to the next event.
            let answer = text::forced(&stream.committed).to_owned();
            ensure!(stream.push(packet)?.len() == 1, "missing partial");
            let (first, ids) = std::mem::take(&mut stream.trace);
            cases.push((stream.states.audio.clone(), answer, first, ids[0]));
        }
        ensure!(cases.len() == 13, "wrong number of partials");
        let header = text::token_parts(&model.decoder.artifact, text::STREAM, "")?
            .0
            .len();
        let mut control = model.decoder.session(MAX_CONTEXT, 256)?;
        let mut candidate = model.decoder.session(MAX_CONTEXT, 256)?;
        let schedule = [false, true]
            .into_iter()
            .chain([false, true, true, false].repeat(4));
        for (turn, reuse) in schedule.enumerate() {
            let work = if reuse { &mut candidate } else { &mut control };
            work.reset();
            let mut events = vec![];
            let mut previous = 0;
            for (audio, answer, first, id) in &cases {
                let mut p = EventProfile::default();
                let result = objc2::rc::autoreleasepool(|_| {
                    text::decode(
                        &model.decoder,
                        work,
                        audio,
                        text::Prompt {
                            instruction: text::STREAM,
                            answer,
                            reuse_audio: reuse,
                        },
                        1,
                        Some(&mut p),
                    )
                })?;
                ensure!(
                    result
                        .first
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(first.iter().map(|v| v.to_bits()))
                        && result.ids == [*id]
                        && p.calls.len() == 1
                        && result.reused_rows == if reuse { previous } else { 0 }
                        && (result.timing.tensor_dispatches > 0) == tensor_ops,
                    "changed scores, ID or prefill"
                );
                let rows = p.input.len() / HIDDEN;
                ensure!(
                    rows == p.calls[0].rows + result.reused_rows,
                    "wrong row count"
                );
                previous = header + audio.len() / HIDDEN;
                events.push(json!({"rows":rows,"reused":result.reused_rows,
                    "first_id_ms":p.first_id_ms,"gpu_ms":p.calls[0].gpu_ms}));
            }
            if turn >= 2 {
                let record = json!({"device":model.backend(),"tensor_ops":tensor_ops,
                    "revision":card["revision"],"turn":turn-2,"reuse":reuse,"events":events});
                writeln!(out, "{record}")?;
            }
        }
    }
    Ok(())
}
