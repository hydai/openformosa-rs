//! D125. Hold the first two packets fixed and move the wait before or
//! between them. Each trial starts with an independently verified INT8 step.
use super::{
    half_head_bench::{baseline, signature},
    head_windows::model,
    *,
};
use crate::ops::{
    CommandWindow,
    metal::{HeadProbe, uptime},
};
use std::time::{Duration, Instant};

const PRIME: &str = "mixed-02";
const NS_PER_MS: u64 = 1_000_000;
// Prime completion -> packet 1, packet 1 start -> packet 2 (ms).
const GAPS: [(u64, u64); 9] = [
    (0, 0),
    (0, 640),
    (160, 640),
    (320, 640),
    (480, 640),
    (640, 640),
    (640, 0),
    (0, 1280),
    (1280, 0),
];

struct Frame {
    due_ns: u64,
    start_ns: u64,
    end_ns: u64,
    event: Event,
    profile: EventProfile,
    trace: (Vec<f32>, Vec<u32>),
    windows: Vec<CommandWindow>,
}

impl Frame {
    fn push(
        session: &mut Session<'_>,
        probe: &HeadProbe,
        pcm: &[i16],
        epoch: f64,
        due_ns: u64,
    ) -> Result<Self> {
        let now = || -> Result<u64> {
            let elapsed = uptime() - epoch;
            ensure!(elapsed.is_finite() && elapsed >= 0., "invalid trial clock");
            Ok((elapsed * 1e9) as u64)
        };
        while let Some(delay) = due_ns.checked_sub(now()?).filter(|&d| d > 0) {
            std::thread::sleep(Duration::from_nanos(delay));
        }
        let start_ns = now()?;
        let mut events = session.push(pcm)?;
        let end_ns = now()?;
        ensure!(
            events.len() == 1 && session.last_reused_rows() == 0,
            "unexpected packet or prefix reuse"
        );
        Ok(Self {
            due_ns,
            start_ns,
            end_ns,
            event: events.pop().unwrap(),
            profile: std::mem::take(session.profile.as_deref_mut().context("no profile")?),
            trace: std::mem::take(&mut session.trace),
            windows: probe.windows.take(),
        })
    }

    fn checked(self, epoch: f64, index: usize, expected: &Value) -> Result<Value> {
        let sig = signature(&self.event, &self.profile, &self.trace, 0, false)?;
        ensure!(
            self.event.sequence == index
                && self.event.final_text.is_none()
                && self.windows.len() == self.event.decoder_steps
                && self.profile.calls[0].rows == if index == 0 { 32 } else { 40 }
                && expected["prefill"]["rows"] == self.profile.calls[0].rows,
            "decoder layout"
        );
        for (k, v) in sig.as_object().unwrap() {
            ensure!(expected[k] == *v, "changed {k} in packet {index}");
        }
        let submit_ms: Vec<_> = self
            .windows
            .iter()
            .map(|w| (w.commit_uptime_s - epoch) * 1e3)
            .collect();
        Ok(
            json!({"index":index,"due_ns":self.due_ns,"start_ns":self.start_ns,"end_ns":self.end_ns,
            "signature":sig,"int8_calls":self.event.decoder_timing.int8_mlp_calls,"head_calls":self.event.decoder_timing.half_head_calls,
            "decoder":self.event.decoder_timing,"profile":self.profile,"windows":self.windows,"submit_ms":submit_ms}),
        )
    }
}

struct Clip {
    name: String,
    pcm: Vec<i16>,
    expected: Value,
}

fn trial(
    session: &mut Session<'_>,
    probe: &HeadProbe,
    prime: &Clip,
    clip: &Clip,
    gap: (u64, u64),
) -> Result<Value> {
    session.reset();
    let epoch = uptime();
    ensure!(
        epoch > 0. && epoch.is_finite() && probe.windows.borrow().is_empty(),
        "bad trial start"
    );
    let warm = Frame::push(session, probe, &prime.pcm[..CHUNK], epoch, 0)?;
    ensure!(warm.windows.len() == 2, "expected one priming token");
    session.reset();
    let first = Frame::push(
        session,
        probe,
        &clip.pcm[..CHUNK],
        epoch,
        warm.end_ns + gap.0 * NS_PER_MS,
    )?;
    let second = Frame::push(
        session,
        probe,
        &clip.pcm[CHUNK..],
        epoch,
        first.start_ns + gap.1 * NS_PER_MS,
    )?;
    ensure!(
        second.windows.len() > 1,
        "second packet missing single-token step"
    );
    // Hash and write only after all three pushes. No absolute host times,
    // model inputs, raw scores, text or IDs are serialized.
    Ok(json!({"name":clip.name,"gap":gap,
        "prime":warm.checked(epoch,0,&prime.expected[0])?,
        "first":first.checked(epoch,0,&clip.expected[0])?,
        "second":second.checked(epoch,1,&clip.expected[1])?}))
}

fn schedule(order: &str) -> Result<Vec<(usize, usize)>> {
    let mut jobs: Vec<_> = (0..8)
        .flat_map(|clip| (0..GAPS.len()).map(move |gap| (clip, gap)))
        .collect();
    match order {
        "clip" => {}
        "gap" => jobs.sort_unstable_by_key(|&(clip, gap)| (gap, clip)),
        _ => anyhow::bail!("BLACKBEAR_IDLE_ORDER must be clip or gap"),
    }
    Ok(jobs)
}

#[test]
fn orders_cover_the_same_grid() -> Result<()> {
    let a = schedule("clip")?;
    let mut b = schedule("gap")?;
    assert_ne!(a, b);
    b.sort_unstable();
    assert_eq!(a, b);
    assert_eq!(a.len(), 72);
    assert_eq!(
        GAPS.into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        9
    );
    assert!(schedule("other").is_err());
    Ok(())
}

#[test]
#[ignore = "D117 prefill, D121 positions, authorized BlackBear FP32 and Metal 4, run alone"]
fn intervals() -> Result<()> {
    let order = std::env::var("BLACKBEAR_IDLE_ORDER")?;
    let mut jobs = schedule(&order)?;
    let (local, card, _) = fixture()?;
    let positions = int8_stages::positions()?;
    let targets = int8_stages::targets(&card, &positions)?;
    let (header, reference, checksum) = baseline(&card)?;
    ensure!(
        targets.len() == 8 && positions.len() == 17,
        "expected D121 positions"
    );
    let mut clips = Vec::new();
    for name in targets.into_keys() {
        let row = &card["cases"][&name];
        let mut pcm = recording(&local, &name, row)?;
        ensure!(
            row["language"] == "zh" && pcm.len() >= 2 * CHUNK,
            "wrong recording"
        );
        pcm.truncate(2 * CHUNK);
        let expected = reference.get(&name).context("no D117 case")?["events"].clone();
        clips.push(Clip {
            name,
            pcm,
            expected,
        });
    }
    let prime = clips
        .iter()
        .find(|c| c.name == PRIME)
        .context("missing prime")?;
    ensure!(
        clips.iter().filter(|c| c.expected[0]["steps"] == 1).count() == 4,
        "unexpected split"
    );
    let start = Instant::now();
    let snapshot = Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?;
    let verify_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let (model, probe) = model(snapshot, false)?;
    let model_ms = start.elapsed().as_secs_f64() * 1e3;
    ensure!(
        header["device"] == model.backend()
            && model.fallback.is_none()
            && probe.packed_bytes == 0
            && !probe.use_half.get(),
        "wrong backend"
    );
    let start = Instant::now();
    let mut session = model.session(Options::default(), Mode::Incremental)?;
    session.set_profiling(true);
    let session_ms = start.elapsed().as_secs_f64() * 1e3;
    for clip in &clips {
        trial(&mut session, &probe, prime, clip, (0, 0))?;
    }
    let dir = local.join("d125");
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let name = format!("idle-{order}-{stamp}.jsonl");
    let mut out = fs::File::create_new(dir.join(&name))?;
    let meta = json!({"device":header["device"],"source":card["source"],"revision":card["revision"],
        "baseline":checksum,"positions":positions,"order":order,"gaps":GAPS,"prime":PRIME,
        "verify_ms":verify_ms,"model_ms":model_ms,"session_ms":session_ms,"tensor_ops":true,"int8_mlp":true,
        "packed_bytes":probe.packed_bytes});
    writeln!(out, "{meta}")?;
    eprintln!("{name}: 8 clips verified");
    for turn in 0..2 {
        for (slot, &(i, j)) in jobs.iter().enumerate() {
            let mut row = trial(&mut session, &probe, prime, &clips[i], GAPS[j])
                .with_context(|| format!("turn {turn}, slot {slot}"))?;
            row["turn"] = json!(turn);
            row["slot"] = json!(slot);
            writeln!(out, "{row}")?;
        }
        eprintln!("{order} turn {turn}: {} matched", jobs.len());
        jobs.reverse();
    }
    Ok(())
}
