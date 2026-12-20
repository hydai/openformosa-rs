//! D133. One fixed decoder per process. Derive draft matches from the previous
//! partial only; keep all token IDs, logits and captions in memory.
use super::{
    half_head_bench::{baseline, checked_signature},
    head_windows::{Extra, load},
    *,
};
use std::time::{Duration, Instant};

pub(super) fn suffix<'a>(prev: &'a str, committed: &str) -> &'a str {
    // Agreement ignores punctuation and case. The actual prompt doesn't.
    prev.strip_prefix(text::forced(committed)).unwrap_or("")
}

fn matches(draft: &[u32], choices: &[u32]) -> usize {
    draft
        .iter()
        .zip(choices)
        .take_while(|(a, b)| **a != crate::EOS && a == b)
        .count()
}

// A/B isolate attention and prefetch at constant residency. C/R omit both
// FP16 copies. V reads a separate FP16 vocabulary instead of B's projections.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Resident,
    Attention,
    Control,
    Reuse,
    Vocabulary,
}

impl Arm {
    fn parse(tag: &str) -> Result<Self> {
        Ok(match tag.as_bytes() {
            [b'a', b'1' | b'2'] => Self::Resident,
            [b'b', b'1' | b'2'] => Self::Attention,
            [b'c', b'1' | b'2'] => Self::Control,
            [b'r', b'1' | b'2'] => Self::Reuse,
            [b'v', b'1' | b'2'] => Self::Vocabulary,
            _ => anyhow::bail!("unknown fixed pass"),
        })
    }

    fn extra(self) -> Extra {
        match self {
            Self::Resident | Self::Attention => Extra::Attention,
            Self::Control | Self::Reuse => Extra::None,
            Self::Vocabulary => Extra::Head,
        }
    }
}

#[test]
fn draft_is_literal_and_stops_at_first_difference() {
    assert_eq!(suffix("今天，下雨", "今天，下"), "下雨");
    assert_eq!(suffix("今天下雨", "今天，"), "");
    assert_eq!(suffix("今天下雨", "今天"), "今天下雨");
    assert_eq!(suffix("", ""), "");
    assert_eq!(matches(&[2, 3, 4], &[2, 9, 4]), 1);
    assert_eq!(matches(&[2, 3], &[2]), 1);
    assert_eq!(matches(&[2, crate::EOS], &[2, crate::EOS]), 1);
    assert_eq!(matches(&[], &[2]), 0);
}

#[test]
#[ignore = "D117, authorized BlackBear, D114 speech and Metal 4. Run serially"]
fn paced() -> Result<()> {
    let (local, card, _) = fixture()?;
    let (base, reference, checksum) = baseline(&card)?;
    let tag = std::env::var("BLACKBEAR_FIXED_RUN")?;
    let arm = Arm::parse(&tag)?;
    let attention = arm == Arm::Attention;
    let head = arm == Arm::Vocabulary;
    let prefetch = head || attention;
    let dir =
        PathBuf::from(std::env::var_os("BLACKBEAR_FIXED_DIR").context("set BLACKBEAR_FIXED_DIR")?);
    fs::create_dir_all(&dir)?;
    ensure!(
        dir.canonicalize()?.starts_with(local.canonicalize()?),
        "keep logs under .local"
    );
    let mut out = std::io::BufWriter::new(fs::File::create_new(dir.join(format!("{tag}.jsonl")))?);
    let mut clips = Vec::new();
    for (name, row) in card["cases"].as_object().context("missing cases")? {
        let pcm = recording(&local, name, row)?;
        clips.push((
            name.as_str(),
            row["language"].as_str().context("language")?,
            pcm,
        ));
    }
    clips.sort_by_key(|(n, _, _)| (&n[n.len() - 2..], *n));
    let unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let start = Instant::now();
    let snapshot = Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?;
    let verified = start.elapsed();
    let (mut model, probe) = load(snapshot, arm.extra())?;
    if arm == Arm::Reuse {
        model.prefix = PrefixPolicy::Always;
    }
    let ready = start.elapsed();
    ensure!(
        model.fallback.is_none() && base["device"] == model.backend(),
        "wrong device"
    );
    probe.use_attention.set(attention);
    probe.use_half.set(head);
    probe.use_prefetch.set(prefetch);
    let make = |language: &str| {
        let mut s = model.session(
            Options {
                language: language.into(),
                ..Default::default()
            },
            Mode::Incremental,
        )?;
        s.set_profiling(true);
        Ok::<_, anyhow::Error>(s)
    };
    let mut zh = make("zh")?;
    let mut nan = make("nan")?;
    let sessions = start.elapsed() - ready;
    let origin = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let clock = Instant::now();
    let header = json!({"tag":tag,"revision":card["revision"],"source":card["source"],
        "baseline":checksum,"device":model.backend(),"both":attention,"unix_ns":unix,"clock_ns":origin,
        "attention_bytes":probe.attention_bytes,"head_bytes":probe.packed_bytes,
        "verify_ms":verified.as_secs_f64()*1000.,"model_ms":(ready-verified).as_secs_f64()*1000.,
        "sessions_ms":sessions.as_secs_f64()*1000.});
    writeln!(out, "{header}")?;
    let mut base_samples = 0;
    for (name, language, pcm) in clips {
        let session = match language {
            "zh" => &mut zh,
            "nan" => &mut nan,
            _ => anyhow::bail!("unknown task"),
        };
        session.reset();
        let mut saved_rows = 0;
        let (packets, tail) = pcm.as_chunks::<CHUNK>();
        let expected = reference.get(name).context("missing D117 clip")?["events"]
            .as_array()
            .context("missing history")?;
        ensure!(
            expected.len() == packets.len() + 1,
            "incomplete D117 history"
        );
        for (index, target) in expected.iter().enumerate() {
            let partial = packets.get(index);
            let pos = ((index + 1) * CHUNK).min(pcm.len());
            let due = Duration::from_nanos((base_samples + pos) as u64 * 62_500);
            let draft = if partial.is_some() {
                model
                    .decoder
                    .artifact
                    .encode(suffix(&session.prev, &session.committed))?
            } else {
                Vec::new()
            };
            std::thread::sleep(due.saturating_sub(clock.elapsed()));
            let start_ns = clock.elapsed().as_nanos();
            let event = if let Some(packet) = partial {
                let mut update = session.push(packet)?;
                ensure!(update.len() == 1, "missing partial");
                update.pop().unwrap()
            } else {
                ensure!(session.push(tail)?.is_empty(), "unexpected partial");
                session.finish()?
            };
            let end_ns = clock.elapsed().as_nanos();
            let windows = probe.windows.take();
            let profile = session.last_profile().context("no profile")?;
            let keep = arm == Arm::Reuse && partial.is_some();
            let reused = if keep { saved_rows } else { 0 };
            let sig = checked_signature(
                &event,
                profile,
                &session.trace,
                session.last_reused_rows(),
                prefetch,
                head,
            )?;
            let t = event.decoder_timing;
            let n = event.decoder_steps - 1;
            ensure!(
                event.sequence == index
                    && event.final_text.is_none() == partial.is_some()
                    && windows.len() == n + 1
                    && t.half_attention_calls == usize::from(attention) * 88 * n
                    && t.int8_token_dispatches == 469 * n
                    && t.fused_mlp_calls == 0
                    && session.prefill.saved == keep
                    && session.last_reused_rows() == reused
                    && profile.calls[0].rows + reused == target["prefill"]["rows"]
                    && sig
                        .as_object()
                        .unwrap()
                        .iter()
                        .all(|(k, v)| k == "reused" || target[k] == *v),
                "D117 or dispatch mismatch at {name} packet {index}"
            );
            saved_rows =
                target["prompt"].as_u64().context("missing prompt")? as usize + event.audio_rows;
            let row = json!({"name":name, "index":index,"signature":sig,"checkpointed":keep,
                "due_ns":due.as_nanos(),"start_ns":start_ns,"end_ns":end_ns,
                "profile":profile,"windows":windows,"decoder":t,"int8_calls":t.int8_mlp_calls,
                "token_dispatches":t.int8_token_dispatches,"attention_calls":t.half_attention_calls,
                "prefetch_calls":t.prefetch_calls,"head_calls":t.half_head_calls,
                "fused_mlp_calls":t.fused_mlp_calls,"draft":draft.len(),
                "matched":matches(&draft, &session.trace.1)});
            writeln!(out, "{row}")?;
        }
        base_samples += pcm.len();
        out.flush()?;
    }
    Ok(())
}
