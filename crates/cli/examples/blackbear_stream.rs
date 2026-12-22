//! Offline FP32 speech validation. Only hashes and measurements leave the process.
use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use openformosa_rs_runtime::{
    MetalOptions,
    blackbear::{self, Mode, Model, Options, Session, Snapshot},
    sha256,
};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    path::PathBuf,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const STEP: usize = 10240;
const NS_PER_SAMPLE: u64 = 62500;

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum Trial {
    Whole,
    /// One complete incremental pass without waiting for audio to arrive.
    Sweep,
    /// Four passes on one continuous audio clock with a rotating start clip.
    Paced,
    /// D134. One warmup and 25 measured passes on the same clock and model.
    Soak,
    /// Run the first paced pass only, for comparisons across fresh processes.
    PacedOnce,
    /// Two matched pairs of continuous and per-clip clocks, in opposite orders.
    Paired,
    Compare,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Timeline {
    Continuous,
    Isolated,
}

impl Trial {
    fn rounds(self) -> usize {
        match self {
            Self::Paced | Self::Paired => 4,
            Self::Soak => 26,
            Self::Whole | Self::Sweep | Self::PacedOnce => 1,
            Self::Compare => 7,
        }
    }

    fn schedule(self, round: usize) -> Option<(Timeline, usize)> {
        match self {
            Self::Paced | Self::PacedOnce | Self::Soak => Some((Timeline::Continuous, round)),
            Self::Paired => {
                let timeline = if matches!(round, 1 | 2) {
                    Timeline::Isolated
                } else {
                    Timeline::Continuous
                };
                Some((timeline, round / 2))
            }
            _ => None,
        }
    }
}

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// Folder with already converted mono PCM16 samples, one file per reference case.
    #[arg(long)]
    audio: PathBuf,
    #[arg(long)]
    reference: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, value_enum)]
    trial: Trial,
    #[arg(long)]
    tensor_ops: bool,
    /// Read eight KV positions ahead during Metal decode.
    #[arg(long)]
    prefetch_kv: bool,
    /// Quantize single-token MLP projections in groups of 32.
    #[arg(long, conflicts_with = "prefetch_kv")]
    int8_mlp: bool,
    /// Keep the exact instruction and audio prefix between incremental events.
    #[arg(long, conflicts_with_all = ["int8_mlp", "prefetch_kv"])]
    reuse_prefix: bool,
    /// D121 paced comparison. Start saving at 64 full prefill rows.
    #[cfg(feature = "blackbear-validation")]
    #[arg(long, requires_all = ["reuse_prefix", "tensor_ops"], conflicts_with = "profile")]
    tile_prefix: bool,
    /// D123 paced comparison. Read FP16 weights only on single-token outputs.
    #[cfg(feature = "blackbear-validation")]
    #[arg(long, requires_all = ["int8_mlp", "tensor_ops"], conflicts_with = "profile")]
    half_head: bool,
    /// D126. Use FP16 weights for single-token Q, K, V and output projections.
    #[cfg(feature = "blackbear-validation")]
    #[arg(long, requires_all = ["int8_mlp", "tensor_ops"], conflicts_with_all = ["profile", "half_head"])]
    half_attention: bool,
    /// D128. Combine single-token INT8 gate and up projections with SwiGLU.
    #[cfg(feature = "blackbear-validation")]
    #[arg(long, requires_all = ["int8_mlp", "tensor_ops"], conflicts_with_all = ["profile", "half_head", "half_attention"])]
    fused_mlp: bool,
    /// D129. Prefetch eight KV positions on INT8 steps. Add --half-attention for D130.
    #[cfg(feature = "blackbear-validation")]
    #[arg(long, requires_all = ["int8_mlp", "tensor_ops"], conflicts_with_all = ["profile", "half_head", "fused_mlp"])]
    int8_prefetch: bool,
    /// D131. Rotate the start clip in the 30-clip paced-once validation set.
    #[cfg(feature = "blackbear-validation")]
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..30),
          requires_all = ["int8_mlp", "tensor_ops"], conflicts_with_all = ["profile", "half_head", "fused_mlp"])]
    clip_offset: Option<u8>,
    /// Collect per-event and per-decoder-call timings without additional GPU waits.
    #[arg(long)]
    profile: bool,
}

#[cfg(target_os = "macos")]
fn memory() -> Result<Value> {
    let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: the flavor selects rusage_info_v4. The kernel copies the
    // structure into this aligned allocation on success, for our PID only.
    let usage = unsafe {
        if libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        ) != 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        info.assume_init()
    };
    Ok(json!({"bytes":usage.ri_phys_footprint,"peak_bytes":usage.ri_lifetime_max_phys_footprint}))
}

#[cfg(not(target_os = "macos"))]
fn memory() -> Result<Value> {
    anyhow::bail!("requires macOS")
}

struct Clip {
    name: String,
    nan: bool,
    pcm: Vec<i16>,
    expected: String,
}

fn inputs(args: &Args, card: &Value) -> Result<Vec<Clip>> {
    let pins: Value = serde_json::from_str(blackbear::REFERENCE)?;
    ensure!(
        card["revision"] == pins["revision"]
            && card["source"] == pins["commit"]
            && card["max_new_tokens"] == 448,
        "unexpected speech reference"
    );
    let mut clips = Vec::new();
    for (name, row) in card["cases"].as_object().context("missing cases")? {
        ensure!(
            !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "bad case name"
        );
        let bytes = fs::read(args.audio.join(format!("{name}.s16le")))?;
        let (pairs, tail) = bytes.as_chunks::<2>();
        ensure!(
            tail.is_empty()
                && !pairs.is_empty()
                && pairs.len() <= blackbear::CAPACITY
                && row["samples"] == pairs.len()
                && row["pcm_sha256"] == sha256(&bytes),
            "wrong PCM {name}"
        );
        ensure!(
            row["language"] == "nan" || row["language"] == "zh",
            "invalid language"
        );
        clips.push(Clip {
            name: name.clone(),
            nan: row["language"] == "nan",
            pcm: pairs.iter().map(|b| i16::from_le_bytes(*b)).collect(),
            expected: row["text_sha256"]
                .as_str()
                .context("missing output")?
                .to_owned(),
        });
    }
    ensure!(!clips.is_empty(), "empty reference");
    Ok(clips)
}

fn run(
    session: &mut Session<'_>,
    clip: &Clip,
    mode: Mode,
    clock: Instant,
    base_ns: Option<u64>,
) -> Result<Value> {
    session.reset();
    let mut events = Vec::new();
    let mut committed = String::new();
    let mut pos = 0;
    let stride = if mode == Mode::Whole {
        clip.pcm.len()
    } else {
        STEP
    };
    let mut final_hash = None;
    for packet in clip.pcm.chunks(stride) {
        pos += packet.len();
        let due = base_ns.map(|start| start + pos as u64 * NS_PER_SAMPLE);
        if let Some(ns) = due {
            thread::sleep(
                (clock + Duration::from_nanos(ns)).saturating_duration_since(Instant::now()),
            );
        }
        let start = clock.elapsed().as_nanos() as u64;
        let mut emitted = session.push(packet)?;
        let last = pos == clip.pcm.len();
        let has_partial = mode != Mode::Whole && packet.len() == STEP;
        ensure!(
            emitted.len() == usize::from(has_partial),
            "unexpected partial count"
        );
        // EOF and a final full block can share an arrival time. Keep separate timings.
        let mut end = clock.elapsed().as_nanos() as u64;
        let mut begin = start;
        let mut partial = emitted.pop();
        for eof in [false, true] {
            let e = if eof {
                if !last {
                    continue;
                }
                if has_partial {
                    begin = clock.elapsed().as_nanos() as u64;
                }
                let result = session.finish()?;
                end = clock.elapsed().as_nanos() as u64;
                result
            } else if let Some(event) = partial.take() {
                event
            } else {
                continue;
            };
            ensure!(
                e.sequence == events.len()
                    && e.final_text.is_some() == eof
                    && e.decoder_timing.gpu_ms > 0.,
                "bad event"
            );
            if eof {
                ensure!(
                    e.partial.is_empty() && e.final_text.as_deref() == Some(&e.committed),
                    "bad final"
                );
                final_hash = Some(sha256(e.committed.as_bytes()));
            } else {
                ensure!(
                    e.committed.starts_with(&committed),
                    "committed text changed"
                );
                committed.clone_from(&e.committed);
            }
            let mut event = json!({"due_ns":due,"start_ns":begin,"end_ns":end,
                "steps":e.decoder_steps,"rows":e.audio_rows,
                "prefetch_calls":e.decoder_timing.prefetch_calls,
                "int8_mlp_calls":e.decoder_timing.int8_mlp_calls,
                "reused_rows":session.last_reused_rows(),
                "partial":sha256(e.partial.as_bytes()),"committed":sha256(e.committed.as_bytes()),
                "decoder":e.decoder_timing,"encoder":e.encoder_timing});
            #[cfg(feature = "blackbear-validation")]
            {
                let (rows, saved) = session.last_prefill();
                event["full_rows"] = json!(rows);
                event["checkpointed"] = json!(saved);
                event["half_head_calls"] = json!(e.decoder_timing.half_head_calls);
                event["half_attention_calls"] = json!(e.decoder_timing.half_attention_calls);
                event["fused_mlp_calls"] = json!(e.decoder_timing.fused_mlp_calls);
                event["ids_sha256"] =
                    json!(session.last_choice_sha256().context("missing choices")?);
            }
            if let Some(p) = session.last_profile() {
                ensure!(p.calls.len() == e.decoder_steps, "decoder profile mismatch");
                event["profile"] = json!(p);
            }
            events.push(event);
        }
    }
    let output = final_hash.context("no final")?;
    Ok(
        json!({"name":clip.name,"mode":format!("{mode:?}"),"ok":output==clip.expected,
        "events":events,"memory":memory()?}),
    )
}

fn load_model(args: &Args, snapshot: Snapshot) -> Result<Model> {
    #[cfg(feature = "blackbear-validation")]
    if args.tile_prefix {
        return Model::metal_tile_prefix(snapshot);
    }
    #[cfg(feature = "blackbear-validation")]
    if args.half_head {
        return Model::metal_int8_half_head(snapshot);
    }
    #[cfg(feature = "blackbear-validation")]
    if args.half_attention && args.int8_prefetch {
        return Model::metal_int8_half_attention_prefetch(snapshot);
    }
    #[cfg(feature = "blackbear-validation")]
    if args.half_attention {
        return Model::metal_int8_half_attention(snapshot);
    }
    #[cfg(feature = "blackbear-validation")]
    if args.fused_mlp {
        return Model::metal_int8_fused_mlp(snapshot);
    }
    #[cfg(feature = "blackbear-validation")]
    if args.int8_prefetch {
        return Model::metal_int8_prefetch(snapshot);
    }
    if args.reuse_prefix {
        Model::metal_prefix(snapshot, args.tensor_ops)
    } else if args.int8_mlp {
        Model::metal_int8(snapshot, args.tensor_ops)
    } else if args.prefetch_kv {
        Model::metal_prefetch(snapshot, args.tensor_ops)
    } else {
        Model::metal(
            snapshot,
            false,
            MetalOptions {
                split_k: false,
                tensor_ops: args.tensor_ops,
            },
        )
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.reuse_prefix || args.trial != Trial::Whole,
        "--reuse-prefix requires streaming"
    );
    #[cfg(feature = "blackbear-validation")]
    ensure!(
        !(args.tile_prefix
            || args.half_head
            || args.half_attention
            || args.fused_mlp
            || args.int8_prefetch
            || args.clip_offset.is_some())
            || args.trial == Trial::PacedOnce,
        "validation experiments require --trial paced-once"
    );
    let raw = fs::read(&args.reference)?;
    let card: Value = serde_json::from_slice(&raw)?;
    let clips = inputs(&args, &card)?;
    let mut file = File::create_new(&args.output)?;
    let unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let start = Instant::now();
    let snapshot = Snapshot::open(&args.model)?;
    let verified = start.elapsed();
    let model = load_model(&args, snapshot)?;
    let ready = start.elapsed();
    let make = |lang: &str, mode| {
        let mut session = model.session(
            Options {
                language: lang.into(),
                ..Options::default()
            },
            mode,
        )?;
        session.set_profiling(args.profile);
        Ok::<_, anyhow::Error>(session)
    };
    let mode = if args.trial == Trial::Whole {
        Mode::Whole
    } else {
        Mode::Incremental
    };
    let mut zh = make("zh", mode)?;
    let mut nan = make("nan", mode)?;
    let mut replay = (args.trial == Trial::Compare)
        .then(|| make("zh", Mode::Replay))
        .transpose()?;
    let sessions_ms = (start.elapsed() - ready).as_secs_f64() * 1000.;
    // Used only to match the active intervals of independent processes.
    // All in-process latencies are measured with the monotonic clock.
    let clock_unix_ns = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let clock = Instant::now();
    let header = json!({"unix_ms":unix,"trial":format!("{:?}",args.trial),"reference":sha256(&raw),
        "revision":card["revision"],"device":model.backend(),"tensor_ops":args.tensor_ops,
        "profile":args.profile,"prefetch_kv":args.prefetch_kv,"int8_mlp":args.int8_mlp,
        "reuse_prefix":args.reuse_prefix,
        "verify_ms":verified.as_secs_f64()*1000.,"model_ms":(ready-verified).as_secs_f64()*1000.,
        "sessions_ms":sessions_ms,"clock_unix_ns":clock_unix_ns,"memory":memory()?});
    #[cfg(feature = "blackbear-validation")]
    let header = {
        let mut header = header;
        header["tile_prefix"] = json!(args.tile_prefix);
        header["half_head"] = json!(args.half_head);
        header["half_attention"] = json!(args.half_attention);
        header["fused_mlp"] = json!(args.fused_mlp);
        header["prefetch_kv"] = json!(args.prefetch_kv || args.int8_prefetch);
        header["attention_prefetch"] = json!(args.half_attention && args.int8_prefetch);
        if let Some(offset) = args.clip_offset {
            header["clip_offset"] = json!(offset);
        }
        header
    };
    writeln!(file, "{header}")?;
    let mut base_ns = 0;
    let mut mismatches = 0;
    for round in 0..args.trial.rounds() {
        let schedule = args.trial.schedule(round);
        // Paced and Soak retain the unbroken audio clock across rounds.
        // Paired must not inherit any backlog from the preceding condition.
        if args.trial == Trial::Paired {
            base_ns = clock.elapsed().as_nanos() as u64;
        }
        let mut order: Vec<_> = clips.iter().collect();
        if args.trial == Trial::Compare {
            let item = clips
                .iter()
                .find(|c| c.name == "zh-00" && !c.nan)
                .context("missing zh-00")?;
            order = vec![item, item];
        } else if let Some((_, rotation)) = schedule {
            ensure!(clips.len() == 30, "expected 30 speech inputs");
            ensure!(clips.iter().all(|c| c.name.len() >= 2), "short case name");
            // Interleave groups and rotate the first clip across passes.
            order.sort_by_key(|c| (&c.name[c.name.len().saturating_sub(2)..], &c.name));
            let offset = (7 * rotation) % order.len();
            #[cfg(feature = "blackbear-validation")]
            let offset = args.clip_offset.map_or(offset, usize::from);
            order.rotate_left(offset);
        }
        for (slot, clip) in order.into_iter().enumerate() {
            let (session, method) = if let Some(other) = replay.as_mut()
                && (round + slot) % 2 == 1
            {
                (other, Mode::Replay)
            } else if clip.nan {
                (&mut nan, mode)
            } else {
                (&mut zh, mode)
            };
            if matches!(schedule, Some((Timeline::Isolated, _))) {
                base_ns = clock.elapsed().as_nanos() as u64;
            }
            let mut row = run(session, clip, method, clock, schedule.map(|_| base_ns))?;
            row["round"] = json!(round);
            row["slot"] = json!(slot);
            if let Some((timeline, _)) = schedule {
                row["timeline"] = json!(format!("{timeline:?}"));
                row["base_ns"] = json!(base_ns);
            }
            base_ns += clip.pcm.len() as u64 * NS_PER_SAMPLE;
            mismatches += usize::from(row["ok"] != true);
            writeln!(file, "{row}")?;
        }
        eprintln!("pass {} complete, {} mismatches", round + 1, mismatches);
    }
    ensure!(mismatches == 0, "{mismatches} final mismatches");
    Ok(())
}

#[test]
fn validation_experiments_require_the_matching_tensor_backend() {
    let parse = |option: &str, flags: &[&str]| {
        Args::try_parse_from(
            [
                "blackbear_stream",
                "--trial",
                "paced-once",
                "--model",
                "m",
                "--audio",
                "a",
                "--reference",
                "r",
                "--output",
                "o",
                option,
            ]
            .into_iter()
            .chain(flags.iter().copied()),
        )
    };
    for (flag, required, other) in [
        ("--tile-prefix", "--reuse-prefix", "--int8-mlp"),
        ("--half-head", "--int8-mlp", "--reuse-prefix"),
        ("--half-attention", "--int8-mlp", "--reuse-prefix"),
        ("--fused-mlp", "--int8-mlp", "--reuse-prefix"),
        ("--int8-prefetch", "--int8-mlp", "--reuse-prefix"),
    ] {
        assert_eq!(
            parse(flag, &[required, "--tensor-ops"]).is_ok(),
            cfg!(feature = "blackbear-validation")
        );
        assert!(parse(flag, &[required]).is_err());
        assert!(parse(flag, &["--tensor-ops"]).is_err());
        for conflict in ["--profile", other, "--prefetch-kv"] {
            assert!(parse(flag, &[required, "--tensor-ops", conflict]).is_err());
        }
    }
    for (first, second) in [
        ("--half-attention", "--half-head"),
        ("--fused-mlp", "--half-head"),
        ("--fused-mlp", "--half-attention"),
        ("--int8-prefetch", "--half-head"),
        ("--int8-prefetch", "--fused-mlp"),
    ] {
        assert!(parse(first, &["--int8-mlp", "--tensor-ops", second]).is_err());
    }
    let both = ["--int8-mlp", "--tensor-ops", "--half-attention"];
    for offset in ["0", "7", "29"] {
        assert_eq!(
            parse("--clip-offset", &[offset, "--int8-mlp", "--tensor-ops"]).is_ok(),
            cfg!(feature = "blackbear-validation")
        );
    }
    for offset in ["-1", "30"] {
        assert!(parse("--clip-offset", &[offset, "--int8-mlp", "--tensor-ops"]).is_err());
    }
    assert!(parse("--clip-offset", &["7", "--int8-mlp"]).is_err());
    assert_eq!(
        parse("--int8-prefetch", &both).is_ok(),
        cfg!(feature = "blackbear-validation")
    );
    for conflict in [
        "--profile",
        "--reuse-prefix",
        "--half-head",
        "--fused-mlp",
        "--prefetch-kv",
    ] {
        let mut flags = both.to_vec();
        flags.push(conflict);
        assert!(parse("--int8-prefetch", &flags).is_err());
    }
}

#[test]
fn paired_clocks_reverse_order_without_changing_the_workload() {
    use Timeline::{Continuous, Isolated};
    assert_eq!(Trial::PacedOnce.rounds(), 1);
    assert_eq!(Trial::PacedOnce.schedule(0), Trial::Paced.schedule(0));
    assert_eq!(Trial::Paced.rounds(), 4);
    assert_eq!(Trial::Soak.rounds(), 26);
    for i in 0..Trial::Soak.rounds() {
        assert_eq!(Trial::Soak.schedule(i), Some((Continuous, i)));
    }
    assert_eq!(Trial::Paired.rounds(), 4);
    let rounds = |trial: Trial| {
        (0..4)
            .map(|i| trial.schedule(i).unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        rounds(Trial::Paired),
        [
            (Continuous, 0),
            (Isolated, 0),
            (Isolated, 1),
            (Continuous, 1),
        ]
    );
    assert_eq!(
        rounds(Trial::Paced),
        [
            (Continuous, 0),
            (Continuous, 1),
            (Continuous, 2),
            (Continuous, 3),
        ]
    );
    assert_eq!(Trial::Compare.schedule(0), None);
    assert_eq!(Trial::Whole.schedule(0), None);
    assert_eq!(Trial::Sweep.schedule(0), None);
}
