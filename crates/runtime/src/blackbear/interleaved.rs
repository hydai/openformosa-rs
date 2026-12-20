//! D132. Compare adjacent replays without changing weight residency or the
//! decoder input. Captured speech embeddings and raw choices stay in memory.
#[path = "draft.rs"]
mod draft;

use super::{
    half_head_bench::{baseline, signature},
    head_windows::{Extra, load},
    prefix_bench::digest,
    *,
};
use crate::ops::metal::{HeadProbe, ProbeMode};
use std::{
    collections::BTreeMap,
    io::BufWriter,
    time::{Duration, Instant},
};

const INTERVAL: Duration = Duration::from_millis(640);
const PILOT: [(&str, usize); 2] = [("mixed-02", 9), ("mixed-00", 14)];

fn order(position: usize) -> &'static str {
    if position.is_multiple_of(2) {
        "AAABBABAAB"
    } else {
        "AABAABABBA"
    }
}

#[test]
fn adjacent_controls_and_counterbalanced_orders() {
    for i in 0..210 {
        assert_eq!(&order(i)[..2], "AA");
        assert_eq!(&order(i)[2..6], &order(i + 1)[6..]);
        assert_eq!(&order(i)[6..], &order(i + 1)[2..6]);
        assert_eq!(
            &order(i)[2..6],
            if i.is_multiple_of(2) { "ABBA" } else { "BAAB" }
        );
    }
}

struct Partial {
    name: String,
    index: usize,
    language: String,
    committed: String,
    prev: String,
    audio: Vec<f32>,
    ids: Vec<u32>,
    expected: Value,
    prefill: usize,
}

fn capture_partials(
    local: &std::path::Path,
    card: &Value,
    reference: &BTreeMap<String, Value>,
    model: &Model,
) -> Result<Vec<Partial>> {
    let mut inputs = Vec::new();
    let mut names: Vec<_> = reference.keys().collect();
    names.sort_by_key(|n| (&n[n.len() - 2..], *n));
    for name in names {
        let row = &card["cases"][name];
        let pcm = recording(local, name, row)?;
        let language = row["language"].as_str().context("language")?.to_owned();
        let mut session = model.session(
            Options {
                language: language.clone(),
                ..Default::default()
            },
            Mode::Incremental,
        )?;
        session.set_profiling(true);
        let events = reference[name]["events"]
            .as_array()
            .context("D117 history")?;
        ensure!(
            events.len() == pcm.len() / CHUNK + 1,
            "incomplete history for {name}"
        );
        for (index, packet) in pcm.as_chunks::<CHUNK>().0.iter().enumerate() {
            let committed = session.committed.clone();
            let prev = session.prev.clone();
            let mut updates = session.push(packet)?;
            ensure!(
                updates.len() == 1 && updates[0].sequence == index,
                "partial layout"
            );
            let event = updates.pop().unwrap();
            let profile = session.last_profile().context("missing profile")?;
            let expected = signature(
                &event,
                profile,
                &session.trace,
                session.last_reused_rows(),
                None,
            )?;
            let prefill = profile.calls[0].rows;
            ensure!(
                expected
                    .as_object()
                    .unwrap()
                    .iter()
                    .all(|(k, v)| events[index][k] == *v)
                    && events[index]["prefill"]["rows"] == prefill
                    && event.decoder_timing.half_attention_calls == 0,
                "D117 mismatch at {name} packet {index}"
            );
            inputs.push(Partial {
                name: name.clone(),
                index,
                language: language.clone(),
                committed,
                prev,
                audio: session.states.audio.clone(),
                ids: session.trace.1.clone(),
                expected,
                prefill,
            });
        }
    }
    ensure!(
        inputs.len() == 210 && inputs.iter().map(|p| p.ids.len()).sum::<usize>() == 1592,
        "incomplete D131 workload"
    );
    Ok(inputs)
}

struct Replay<'a> {
    model: &'a crate::Model,
    work: crate::Session<'a>,
    probe: &'a HeadProbe,
}

impl Replay<'_> {
    fn run(
        &mut self,
        input: &Partial,
        variant: char,
        clock: Instant,
        due: Duration,
    ) -> Result<Value> {
        let (attention, prefetch) = match variant {
            'A' => (false, false),
            'H' => (true, false),
            'P' => (false, true),
            'B' => (true, true),
            _ => anyhow::bail!("unknown replay variant"),
        };
        self.probe.use_attention.set(attention);
        self.probe.use_prefetch.set(prefetch);
        let mut profile = EventProfile::default();
        let prompt = text::Prompt {
            instruction: text::STREAM,
            answer: text::forced(&input.committed),
            prefix: PrefixPolicy::Off,
        };
        std::thread::sleep(due.saturating_sub(clock.elapsed()));
        let start = clock.elapsed();
        // decode resets the KV and recurrent state before the complete prefill.
        let pred = objc2::rc::autoreleasepool(|_| {
            text::decode(
                self.model,
                &mut self.work,
                &input.audio,
                prompt,
                160,
                Some(&mut profile),
            )
        })?;
        let end = clock.elapsed();
        let windows = self.probe.windows.take();
        let t = pred.timing;
        let tokens = input.ids.len() - 1;
        ensure!(
            pred.ids == input.ids
                && pred.steps == input.ids.len()
                && pred.prefill.reused == 0
                && !pred.prefill.saved
                && pred.prefill.rows == input.prefill
                && self.work.position() == input.prefill + tokens
                && profile.calls.len() == pred.steps
                && profile.calls[0].rows == input.prefill
                && profile.calls[1..].iter().all(|c| c.rows == 1)
                && windows.len() == pred.steps
                && t.tensor_dispatches == 210
                && t.split_attention_calls == 0
                && t.int8_mlp_calls == 87 * tokens
                && t.int8_token_dispatches == 469 * tokens
                && t.half_attention_calls == tokens * usize::from(attention) * 88
                && t.prefetch_calls == tokens * usize::from(prefetch) * 22
                && t.half_head_calls == 0
                && t.fused_mlp_calls == 0,
            "decoder choices or work changed"
        );
        let part = if text::drift(&input.language, &pred.text) {
            String::new()
        } else {
            pred.text
        };
        let committed = text::agree(&input.committed, &input.prev, &part);
        let sig = json!({
            "input":digest(&profile.input, f32::to_le_bytes),"first":digest(&pred.first, f32::to_le_bytes),
            "ids":digest(&pred.ids,u32::to_le_bytes), "partial":sha256(part.as_bytes()),
            "committed":sha256(committed.as_bytes()),"steps":pred.steps,"rows":input.audio.len()/crate::HIDDEN,
            "reused":pred.prefill.reused,"decoder_tensor":t.tensor_dispatches
        });
        ensure!(
            sig.as_object()
                .unwrap()
                .iter()
                .all(|(k, v)| input.expected[k] == *v),
            "input, first scores or caption changed"
        );
        Ok(json!({
            "variant":variant, "due_ns":due.as_nanos() as u64,
            "start_ns":start.as_nanos() as u64,"end_ns":end.as_nanos() as u64,
            "signature":sig,"profile":profile,"decoder":t,"windows":windows,
            "int8_calls":t.int8_mlp_calls,"token_dispatches":t.int8_token_dispatches,
            "attention_calls":t.half_attention_calls,"prefetch_calls":t.prefetch_calls,
            "head_calls":t.half_head_calls, "fused_mlp_calls":t.fused_mlp_calls
        }))
    }
}

#[test]
#[ignore = "D117 full prefill, D114 speech, authorized BlackBear FP32 and Metal 4, run alone"]
fn partials() -> Result<()> {
    experiment(false)
}

#[test]
#[ignore = "D117 full prefill, D114 speech, authorized BlackBear FP32 and Metal 4, run alone"]
fn first_token() -> Result<()> {
    experiment(true)
}

fn experiment(onset: bool) -> Result<()> {
    let (local, card, _) = fixture()?;
    let (base, reference, checksum) = baseline(&card)?;
    ensure!(
        reference.keys().all(|n| card["cases"].get(n).is_some()),
        "unknown clip"
    );
    let start = Instant::now();
    let snapshot = Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?;
    let verify_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let (model, probe) = load(snapshot, Extra::Attention)?;
    let model_ms = start.elapsed().as_secs_f64() * 1e3;
    ensure!(
        model.fallback.is_none() && base["device"] == model.backend(),
        "unexpected backend"
    );
    probe.mode.set(ProbeMode::Plain);
    let inputs = capture_partials(&local, &card, &reference, &model)?;
    let pilot =
        PILOT.map(|(name, index)| inputs.iter().find(|c| c.name == name && c.index == index));
    let [Some(first), Some(second)] = pilot else {
        anyhow::bail!("missing D131 inputs")
    };
    ensure!(
        first.ids.len() == 17 && second.ids.len() == 15,
        "different D131 inputs"
    );
    let start = Instant::now();
    let mut replay = Replay {
        model: &model.decoder,
        work: model.decoder.session(MAX_CONTEXT, 256)?,
        probe: &probe,
    };
    let session_ms = start.elapsed().as_secs_f64() * 1e3;
    probe.mode.set(ProbeMode::Windows);
    for input in &inputs {
        replay
            .run(input, 'B', Instant::now(), Duration::ZERO)
            .with_context(|| format!("preflight {} packet {}", input.name, input.index))?;
    }
    if onset {
        for input in [first, second] {
            for variant in ['H', 'P'] {
                replay.run(input, variant, Instant::now(), Duration::ZERO)?;
            }
        }
    }
    let dir = local.join("d132");
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let prefix = if onset { "onset" } else { "interleaved" };
    let file = format!("{prefix}-{stamp}.jsonl");
    let mut out = BufWriter::new(fs::File::create_new(dir.join(&file))?);
    let meta = json!({
        "device":model.backend(),"source":card["source"],"revision":card["revision"],
        "tensor_ops":true,"int8_mlp":true,"attention_bytes":probe.attention_bytes,"baseline":checksum,
        "verify_ms":verify_ms,"model_ms":model_ms,"session_ms":session_ms,
        "interval_ns":INTERVAL.as_nanos() as u64,"preflight":inputs.len()
    });
    writeln!(out, "{meta}")?;
    out.flush()?;
    eprintln!("{file}: 210 control and candidate inputs verified");
    if onset {
        return compare_gaps(&mut replay, [first, second], &mut out);
    }
    let clock = Instant::now();
    let mut due = INTERVAL;
    for (pos, input) in [first, second].into_iter().chain(&inputs).enumerate() {
        let mut runs = Vec::with_capacity(10);
        for variant in order(pos).chars() {
            let row = replay.run(input, variant, clock, due).with_context(|| {
                format!("{} packet {}, slot {}", input.name, input.index, runs.len())
            })?;
            runs.push(row);
            due += INTERVAL;
        }
        let row =
            json!({"pilot":pos<PILOT.len(),"name":input.name,"index":input.index,"runs":runs});
        writeln!(out, "{row}")?;
        out.flush()?;
        if pos == 1 || pos >= 2 && (pos - 1).is_multiple_of(30) {
            eprintln!("pilot and {} of 210 partials verified", pos - 1);
        }
    }
    Ok(())
}

// Hold the start times of both B calls fixed. Skip the intervening
// slots or fill them with A, either individual change, or B itself.
fn compare_gaps(
    replay: &mut Replay<'_>,
    inputs: [&Partial; 2],
    out: &mut impl Write,
) -> Result<()> {
    let mut jobs = Vec::new();
    for gap in [1, 2] {
        for input in inputs {
            for fill in ['-', 'A', 'H', 'P', 'B'] {
                jobs.push((input, gap, fill));
            }
        }
    }
    let clock = Instant::now();
    let mut due = INTERVAL;
    for pass in 0..2 {
        for &(input, gap, fill) in &jobs {
            let mut runs = Vec::new();
            for i in 0..gap + 2 {
                let variant = if i == 0 || i == gap + 1 { 'B' } else { fill };
                if variant != '-' {
                    runs.push(replay.run(input, variant, clock, due)?);
                }
                due += INTERVAL;
            }
            let row = json!({"pass":pass,"gap":gap,"fill":fill,"name":input.name,"index":input.index,"runs":runs});
            writeln!(out, "{row}")?;
            out.flush()?;
        }
        jobs.reverse();
    }
    Ok(())
}
