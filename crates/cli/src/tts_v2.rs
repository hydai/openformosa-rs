//! BlueMagpie V2 single-shot and persistent CLI, with no child processes.
mod wav;

use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use openformosa_rs_runtime::bluemagpie_v2::{
    layout::Fit,
    synthesis::{
        Device, FlowOptions, FlowOutputTile, FlowProfile, MetalBatchClock, Options as Settings,
        SealThreads, Synthesizer, VoiceDevice,
    },
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Backend {
    Auto,
    Cpu,
    Metal,
    Tensor,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum VoiceBackend {
    Cpu,
    Metal,
}

#[derive(Args)]
pub(super) struct Options {
    /// Root containing the pinned V2 assets, Barbet and converted tables.
    #[arg(long)]
    assets: PathBuf,
    /// Auto prefers TensorOps with 16x32 tiles and parallel CPU voice, then Metal, then CPU.
    /// Explicit devices retain their original settings. AudioSeal uses CPU.
    #[arg(long, value_enum, default_value = "auto")]
    device: Backend,
    /// Select the speaker prior independently from the acoustic model.
    #[arg(long, value_enum, default_value = "cpu")]
    voice_device: VoiceBackend,
    /// FFN matrix tile for V2 flow. 16x32 uses TensorOps for projections of up to 512 rows.
    #[arg(long, value_parser=["64x64","16x32"])]
    flow_tile: Option<String>,
    /// Override the second flow FFN projection only (requires --flow-tile 16x32).
    /// 16x32-long extends 16x32 above 512 rows. Other overrides affect short matrices.
    /// 32x32 requires a multiple of 32 active rows and otherwise uses 16x32.
    #[arg(long, value_parser=["16x16","16x64","32x32","16x32-long"])]
    flow_out_tile: Option<String>,
    /// Fuse the 16x32 input projection, bias and SiLU (experimental, requires --flow-tile 16x32).
    #[arg(long)]
    flow_fuse_silu: bool,
    /// Per-step timings, or intrusive per-dispatch Metal counter sampling.
    #[arg(long,value_parser=["steps","stages"])]
    profile_flow: Option<String>,
    /// Report per-chunk planning times and Metal text command timestamps.
    #[arg(long)]
    profile_plan: bool,
    /// CPU AudioSeal worker count (default 4), overridable per batch line.
    #[arg(long,value_parser=["4","8"])]
    seal_threads: Option<String>,
    /// Report per-stage CPU AudioSeal timings after full utterance assembly.
    #[arg(long)]
    profile_seal: bool,
    /// Report batch-relative first submit and last GPU end on the Metal inference thread.
    #[arg(long, requires = "batch")]
    profile_intervals: bool,
    /// Sample the CPU speaker concurrently with Metal or TensorOps text encoding.
    #[arg(long)]
    overlap_voice: bool,
    #[arg(long, required_unless_present = "batch")]
    text: Option<String>,
    /// New .wav file in an existing directory. Existing names are never replaced.
    #[arg(long, required_unless_present = "batch")]
    output: Option<PathBuf>,
    /// Read one {"text":...,"output":...,"options":{...}} request per stdin line.
    /// With --flow-out-tile 16x32-long, a line can set "flow_out_tile":"inherit"
    /// to use the original projection for that utterance only.
    #[arg(long,conflicts_with_all=["text","output","seed","rng","steps","cfg","duration","max_chars","fit","continuity"])]
    batch: bool,
    #[arg(long, allow_negative_numbers = true, default_value_t = 17)]
    seed: i64,
    /// Normal draws for the pinned PyTorch 2.11 reference. MPS requires Metal.
    #[arg(long, default_value = "cpu", value_parser = super::rng_parser())]
    rng: openformosa_rs_runtime::TtsRng,
    #[arg(long, default_value_t = 8)]
    steps: usize,
    #[arg(long, default_value_t = 2.5)]
    cfg: f64,
    #[arg(long, default_value_t = 60)]
    max_chars: usize,
    #[arg(long)]
    continuity: bool,
    /// Target seconds. Overflow is reported without truncating the speech.
    #[arg(long)]
    duration: Option<f64>,
    #[arg(long,default_value="auto",value_parser=["auto","fill","max"])]
    fit: String,
}

#[derive(Default, Deserialize)]
#[serde(try_from = "String")]
struct RequestTile(Option<FlowOutputTile>);

impl TryFrom<String> for RequestTile {
    type Error = &'static str;

    fn try_from(value: String) -> std::result::Result<Self, Self::Error> {
        match value.as_str() {
            "inherit" => Ok(Self(Some(FlowOutputTile::Inherit))),
            "16x32-long" => Ok(Self(Some(FlowOutputTile::Long16x32))),
            _ => Err("flow_out_tile must be inherit or 16x32-long"),
        }
    }
}

impl RequestTile {
    fn resolve(&self, loaded: FlowOutputTile) -> Result<FlowOutputTile> {
        ensure!(
            self.0.is_none() || loaded == FlowOutputTile::Long16x32,
            "per-request flow_out_tile requires --flow-out-tile 16x32-long"
        );
        Ok(self.0.unwrap_or(loaded))
    }
}

fn read_seal_threads<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<SealThreads>, D::Error> {
    SealThreads::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default, deserialize_with = "read_seal_threads")]
    seal_threads: Option<SealThreads>,
    #[serde(default)]
    flow_out_tile: RequestTile,
    text: String,
    output: PathBuf,
    #[serde(default)]
    options: Settings,
}

impl Request {
    fn validate(&self) -> Result<()> {
        self.options.validate(&self.text)?;
        let path = &self.output;
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        ensure!(
            dir.is_dir()
                && path
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("wav"))
                && path
                    .symlink_metadata()
                    .is_err_and(|e| e.kind() == io::ErrorKind::NotFound),
            "choose a new .wav path in an existing directory"
        );
        Ok(())
    }

    fn write(
        self,
        model: &mut Synthesizer,
        output: FlowOutputTile,
        seal: SealThreads,
        clock: Option<&MetalBatchClock>,
    ) -> Result<Value> {
        let start = Instant::now();
        let mut render =
            || model.synthesize_with_execution(&self.text, &self.options, output, seal);
        let ((audio, stats), interval) = if let Some(clock) = clock {
            let (result, span) = clock.measure(render)?;
            (result, Some(span))
        } else {
            (render()?, None)
        };
        let saving = interval.map(|_| Instant::now());
        let receipt = wav::save(&self.output, &audio)?;
        let wav_ms = saving.map(|t| t.elapsed().as_secs_f64() * 1000.);
        let mut row = json!({
            "ok":true,"backend":model.backend(),"voice_backend":model.voice_backend(),"seed":self.options.seed,"rng":self.options.rng,"steps":self.options.steps,
            "cfg":self.options.cfg,"sample_rate":16000,"samples":audio.samples.len(),
            "pad":audio.pad,"overflow":audio.overflow,"audio_sha256":audio.output,
            "watermark":"AudioSeal","wav":receipt,"timing":stats,
            "request_ms":start.elapsed().as_secs_f64()*1000.,
            "peak_rss_bytes":super::rss::peak_rss_bytes()
        });
        if let Some(span) = interval {
            row["metal_interval"] = json!(span);
            row["wav_write_ms"] = json!(wav_ms);
        }
        Ok(row)
    }
}

fn batch(
    mut input: impl BufRead,
    mut output: impl Write,
    mut render: impl FnMut(Request) -> Result<Value>,
) -> Result<()> {
    let mut data = Vec::new();
    let mut count = 0;
    let mut failed = 0;
    // Allow JSON escapes for the full 256 KiB input, with bounded framing.
    const LIMIT: u64 = 2 << 20;
    loop {
        data.clear();
        let n = Read::by_ref(&mut input)
            .take(LIMIT + 1)
            .read_until(b'\n', &mut data)?;
        if n == 0 {
            break;
        }
        ensure!(n as u64 <= LIMIT, "oversized V2 input line");
        count += 1;
        let mut row = serde_json::from_slice::<Request>(&data)
            .map_err(anyhow::Error::from)
            .and_then(|req| {
                req.validate()?;
                render(req)
            })
            .unwrap_or_else(|e| {
                failed += 1;
                json!({"ok":false,"error":format!("{e:#}")})
            });
        row["line"] = json!(count);
        writeln!(output, "{row}")?;
        output.flush()?;
    }
    ensure!(count > 0, "missing V2 batch requests");
    ensure!(failed == 0, "{failed} of {count} V2 requests failed");
    Ok(())
}

pub(super) fn run(args: Options, code: &mut u8) -> Result<()> {
    *code = 2;
    let single = if args.batch {
        None
    } else {
        let req = Request {
            seal_threads: None,
            flow_out_tile: RequestTile::default(),
            text: args.text.context("missing text")?,
            output: args.output.context("missing output")?,
            options: Settings {
                seed: args.seed,
                rng: args.rng,
                steps: args.steps,
                cfg: args.cfg,
                max_chars: args.max_chars,
                continuity: args.continuity,
                duration: args.duration,
                fit: match args.fit.as_str() {
                    "fill" => Fit::Fill,
                    "max" => Fit::Max,
                    _ => Fit::Auto,
                },
            },
        };
        req.validate()?;
        Some(req)
    };
    let requested = match args.device {
        Backend::Auto => None,
        Backend::Cpu => Some(Device::Cpu),
        Backend::Metal => Some(Device::Metal),
        Backend::Tensor => Some(Device::Tensor),
    };
    ensure!(
        requested.is_some()
            || (args.flow_tile.is_none() && args.flow_out_tile.is_none() && !args.flow_fuse_silu),
        "explicit flow tiles or fusion require --device tensor"
    );
    ensure!(
        !args.overlap_voice
            || (matches!(requested, Some(Device::Metal | Device::Tensor))
                && matches!(args.voice_device, VoiceBackend::Cpu)),
        "--overlap-voice requires --device metal or tensor and --voice-device cpu"
    );
    ensure!(
        !(args.profile_intervals || args.profile_flow.is_some())
            || matches!(requested, Some(Device::Metal | Device::Tensor)),
        "interval or flow profiling requires --device metal or tensor"
    );
    *code = 3;
    let start = Instant::now();
    let voice = match args.voice_device {
        VoiceBackend::Cpu => VoiceDevice::Cpu,
        VoiceBackend::Metal => VoiceDevice::Metal,
    };
    let flow = FlowOptions {
        small_tiles: args.flow_tile.as_deref() == Some("16x32"),
        fuse_silu: args.flow_fuse_silu,
        profile: match args.profile_flow.as_deref() {
            Some("steps") => FlowProfile::Steps,
            Some("stages") => FlowProfile::Stages,
            _ => FlowProfile::Off,
        },
    };
    let output = match args.flow_out_tile.as_deref() {
        Some("16x16") => FlowOutputTile::Tile16x16,
        Some("16x64") => FlowOutputTile::Tile16x64,
        Some("32x32") => FlowOutputTile::Tile32x32,
        Some("16x32-long") => FlowOutputTile::Long16x32,
        None => FlowOutputTile::Inherit,
        _ => unreachable!("validated flow output tile"),
    };
    let (mut model, device, fallback) = match requested {
        Some(device) => {
            let mut model =
                Synthesizer::load_with_flow_output(&args.assets, device, voice, flow, output)?;
            model.set_voice_overlap(args.overlap_voice)?;
            (model, device, None)
        }
        None => Synthesizer::load_auto(&args.assets, voice)?,
    };
    model.set_plan_profiling(args.profile_plan);
    model.set_seal_profiling(args.profile_seal);
    let load = start.elapsed().as_secs_f64() * 1000.;
    let clock = args
        .profile_intervals
        .then(MetalBatchClock::new)
        .transpose()?;
    let default_seal = args.seal_threads.map(|n| {
        if n == "8" {
            SealThreads::Eight
        } else {
            SealThreads::Four
        }
    });
    let mut render = |req: Request| {
        let effective = req.flow_out_tile.resolve(output)?;
        let choice = req.seal_threads.or(default_seal);
        let seal = choice.unwrap_or_default();
        let mut row = req.write(&mut model, effective, seal, clock.as_ref())?;
        if choice.is_some() || args.profile_seal {
            row["seal_threads"] = json!(seal as u8);
        }
        row["load_ms"] = json!(load);
        if let Some(reason) = &fallback {
            row["fallback"] = json!(reason);
        }
        if device == Device::Tensor {
            row["flow_tile"] = json!(if requested.is_none() || flow.small_tiles {
                "16x32"
            } else {
                "64x64"
            });
            if effective != FlowOutputTile::Inherit
                && let Some(tile) = &args.flow_out_tile
            {
                row["flow_out_tile"] = json!(tile);
            }
            row["flow_fuse_silu"] = json!(args.flow_fuse_silu);
        }
        if let Some(profile) = &args.profile_flow {
            row["profile_flow"] = json!(profile);
        }
        row["device"] = json!(match device {
            Device::Cpu => "cpu",
            Device::Metal => "metal",
            Device::Tensor => "tensor",
        });
        Ok(row)
    };
    *code = 5;
    if let Some(req) = single {
        writeln!(io::stdout().lock(), "{}", render(req)?)?;
        Ok(())
    } else {
        batch(io::stdin().lock(), io::stdout().lock(), render)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_a_strict_per_request_setting() {
        use clap::Parser;
        use openformosa_rs_runtime::TtsRng;
        let mut row = json!({"text":"早安","output":"out.wav"});
        let parse = |x: &Value| serde_json::from_value::<Request>(x.clone()).map(|r| r.options.rng);
        assert_eq!(parse(&row).unwrap(), TtsRng::Cpu);
        row["options"] = json!({"rng":"mps"});
        assert_eq!(parse(&row).unwrap(), TtsRng::Mps);
        for bad in [json!("metal"), json!(1), Value::Null] {
            row["options"]["rng"] = bad;
            assert!(parse(&row).is_err());
        }
        assert!(
            crate::Options::try_parse_from([
                "openformosa-rs",
                "tts-v2",
                "--assets",
                ".",
                "--batch",
                "--rng",
                "mps"
            ])
            .is_err()
        );
    }

    #[test]
    fn automatic_backend_is_distinct_from_manual_gpu_controls() {
        use clap::Parser;
        let parse = |args: &[&str]| {
            let cli = crate::Options::try_parse_from(
                ["openformosa-rs", "tts-v2", "--assets", ".", "--batch"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
            .unwrap();
            let crate::Command::TtsV2(opts) = cli.command else {
                unreachable!()
            };
            opts
        };
        assert!(matches!(parse(&[]).device, Backend::Auto));
        let manual = parse(&["--device", "tensor"]);
        assert!(matches!(manual.device, Backend::Tensor));
        assert!(manual.flow_tile.is_none() && !manual.overlap_voice);
        for args in [
            &["--flow-tile", "16x32"][..],
            &["--flow-out-tile", "16x32-long"],
            &["--flow-fuse-silu"],
            &["--device", "cpu", "--overlap-voice"],
            &[
                "--device",
                "metal",
                "--overlap-voice",
                "--voice-device",
                "metal",
            ],
            &["--device", "cpu", "--profile-flow", "steps"],
        ] {
            let mut code = 0;
            assert!(run(parse(args), &mut code).is_err());
            assert_eq!(code, 2, "must reject {args:?} before loading");
        }
    }

    #[test]
    fn seal_threads_are_numeric_and_per_request() {
        let base = json!({"text":"測試","output":"a.wav"});
        let parse = |row| serde_json::from_value::<Request>(row).map(|r| r.seal_threads);
        assert_eq!(parse(base.clone()).unwrap(), None);
        for n in [4, 8] {
            let mut row = base.clone();
            row["seal_threads"] = json!(n);
            assert_eq!(parse(row).unwrap(), Some(SealThreads::try_from(n).unwrap()));
        }
        for bad in [
            json!(true),
            json!("4"),
            json!(null),
            json!(4.0),
            json!(-1),
            json!(0),
            json!(5),
            json!(12),
        ] {
            let mut row = base.clone();
            row["seal_threads"] = bad;
            assert!(parse(row).is_err());
        }
    }

    #[test]
    fn request_tile_is_strict_and_requires_long_mode() {
        use FlowOutputTile::*;
        let default = json!({"text":"測試","output":"a.wav"});
        let parsed = serde_json::from_value::<Request>(default.clone()).unwrap();
        for loaded in [Inherit, Tile16x16, Tile16x64, Tile32x32, Long16x32] {
            assert_eq!(parsed.flow_out_tile.resolve(loaded).unwrap(), loaded);
            for (value, expected) in [("inherit", Inherit), ("16x32-long", Long16x32)] {
                let mut row = default.clone();
                row["flow_out_tile"] = json!(value);
                let req = serde_json::from_value::<Request>(row).unwrap();
                let result = req.flow_out_tile.resolve(loaded);
                if loaded == Long16x32 {
                    assert_eq!(result.unwrap(), expected);
                } else {
                    assert!(result.is_err());
                }
            }
        }
        for bad in [
            json!("16x32"),
            json!("32x32"),
            json!(null),
            json!(false),
            json!(1),
            json!({"inherit":null}),
        ] {
            let mut row = default.clone();
            row["flow_out_tile"] = bad;
            assert!(serde_json::from_value::<Request>(row).is_err());
        }
    }

    #[test]
    fn batch_recovers_and_keeps_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new.wav");
        let good = json!({"text":"測試","output":path});
        let bad = json!({"text":"測試","output":path,"options":{"step":2}});
        let input = format!("{{\n{bad}\n{good}\n{good}");
        let mut output = vec![];
        let mut calls = 0;
        let status = batch(input.as_bytes(), &mut output, |req| {
            calls += 1;
            ensure!(calls > 1, "simulated error");
            Ok(json!({"ok":true,"steps":req.options.steps}))
        });
        assert_eq!(status.unwrap_err().to_string(), "3 of 4 V2 requests failed");
        let rows: Vec<Value> = output
            .as_slice()
            .lines()
            .map(|x| serde_json::from_str(&x.unwrap()).unwrap())
            .collect();
        assert_eq!(calls, 2);
        assert_eq!(rows.len(), 4);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["line"], i + 1);
            assert_eq!(row["ok"], i == 3);
        }
        assert_eq!(rows[3]["steps"], 8);
        assert!(!path.exists());
    }

    #[test]
    fn empty_and_oversize_batches_stop_early() {
        for data in [vec![], vec![b' '; (2 << 20) + 1]] {
            let mut output = vec![];
            assert!(batch(&data[..], &mut output, |_| panic!()).is_err());
            assert!(output.is_empty());
        }
    }

    #[test]
    fn refuse_existing_and_racing_destinations() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Request {
            seal_threads: None,
            flow_out_tile: RequestTile::default(),
            text: "測試".into(),
            output: dir.path().join("bad.raw"),
            options: Settings::default(),
        };
        assert!(r.validate().is_err());
        r.output.set_extension("wav");
        r.validate().unwrap();
        std::fs::write(&r.output, b"old").unwrap();
        assert!(r.validate().is_err());
        assert!(wav::publish(&r.output, b"new").is_err());
        assert_eq!(std::fs::read(&r.output).unwrap(), b"old");
        #[cfg(unix)]
        {
            r.output = dir.path().join("link.wav");
            std::os::unix::fs::symlink(dir.path().join("missing"), &r.output).unwrap();
            assert!(r.validate().is_err());
            assert!(wav::publish(&r.output, b"new").is_err());
            assert!(r.output.is_symlink());
        }
    }
}
