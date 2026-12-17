use super::Device;
use anyhow::{Context, Result, ensure};
use clap::Args;
use openformosa_rs_runtime::{
    bluemagpie::{self, Model, SAMPLE_RATE, Snapshot},
    sha256,
};
use serde_json::json;
use std::{
    fs::File,
    io::{Cursor, Write},
    path::PathBuf,
    time::Instant,
};

#[derive(Args)]
pub(super) struct Options {
    /// Directory produced by convert_bluemagpie.py.
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    text: String,
    /// Create a mono WAV file. Existing paths are never overwritten.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,
    /// Use the original 64x64 Metal 4 FP32 tiles. Requires --device metal.
    #[arg(long)]
    tensor_ops: bool,
    /// Use 16x32 projections for the 22-row DiT input. Auto prefers this combination.
    #[arg(long, requires = "tensor_ops", value_parser = ["16x32"])]
    flow_tile: Option<String>,
    /// Use the bundled Speaker B vector. The vector and its speech are for research only.
    #[arg(long)]
    research_speaker_b: bool,
    /// Reuse this seed at the beginning of each text chunk.
    #[arg(long, default_value_t = 314159)]
    seed: u32,
    /// Normal draws for the pinned PyTorch 2.15 reference. MPS requires Metal.
    #[arg(long, default_value = "cpu", value_parser = super::rng_parser())]
    rng: openformosa_rs_runtime::TtsRng,
    #[arg(long, default_value_t = 10)]
    steps: usize,
    #[arg(long, default_value_t = 2.)]
    cfg: f32,
    /// Per chunk. One patch spans 160 ms.
    #[arg(long, default_value_t = 160)]
    max_patches: usize,
    #[arg(long, default_value_t = 80)]
    max_chars: usize,
}

fn pcm16(samples: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(
        &mut bytes,
        hound::WavSpec {
            channels: 1,
            sample_rate: SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for &x in samples {
        ensure!(x.is_finite(), "nonfinite waveform");
        writer.write_sample((x * 32768.).round() as i16)?;
    }
    writer.finalize()?;
    Ok(bytes.into_inner())
}

pub(super) fn run(args: Options, code: &mut u8) -> Result<()> {
    *code = 2;
    let opt = bluemagpie::Options {
        seed: args.seed,
        rng: args.rng,
        steps: args.steps,
        cfg: args.cfg,
        max_patches: args.max_patches,
        max_chars: args.max_chars,
    };
    opt.chunks(&args.text)?;
    ensure!(
        !args.tensor_ops || matches!(args.device, Device::Metal),
        "--tensor-ops requires --device metal"
    );
    ensure!(!args.output.try_exists()?, "output path already exists");
    *code = 4;
    ensure!(
        !matches!(args.device, Device::Coreml),
        "BlueMagpie V1 has no Core ML backend"
    );
    *code = 3;
    let start = Instant::now();
    let voice = if args.research_speaker_b {
        eprintln!("Speaker B and speech synthesized with it are for research only.");
        Some(bluemagpie::research_speaker_b(&args.model)?)
    } else {
        None
    };
    let s = Snapshot::open(&args.model)?;
    let verified_ms = start.elapsed().as_secs_f64() * 1000.;
    *code = 4;
    let model = match args.device {
        Device::Cpu => Model::cpu(s)?,
        Device::Auto => Model::auto(s)?,
        Device::Metal if args.flow_tile.is_some() => Model::metal_tiled(s)?,
        Device::Metal => Model::metal(s, false, args.tensor_ops)?,
        Device::Coreml => unreachable!(),
    };
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    *code = 5;
    if let Some(reason) = &model.fallback {
        eprintln!("Using {} after GPU setup error: {reason}", model.backend);
    }
    let begin = Instant::now();
    let speech = model.speak(&args.text, voice.as_ref(), opt)?;
    let wall_ms = begin.elapsed().as_secs_f64() * 1000.;
    let capped = speech.chunks.iter().any(|c| c.reason == "max_len");
    if capped {
        eprintln!("Reached --max-patches. Speech may be truncated.");
    }
    let wav = pcm16(&speech.audio)?;
    File::create_new(&args.output)
        .context("cannot create WAV")?
        .write_all(&wav)?;
    let seconds = speech.audio.len() as f64 / f64::from(SAMPLE_RATE);
    let tile = model
        .tensor_ops
        .then_some(if model.small_dit { "16x32" } else { "64x64" });
    println!(
        "{}",
        json!({"model":"bluemagpie-v1","backend":model.backend,"fallback":model.fallback,
        "tensor_ops":model.tensor_ops,"flow_tile":tile,"audio_vae":"cpu","research_speaker_b":args.research_speaker_b,
        "seed":args.seed,"rng":args.rng,"steps":args.steps,"cfg":args.cfg,"max_patches":args.max_patches,"max_chars":args.max_chars,
        "sample_rate":SAMPLE_RATE,"samples":speech.audio.len(),"seconds":seconds,"wav_sha256":sha256(&wav),
        "peak":speech.audio.iter().copied().map(f32::abs).fold(0.,f32::max),
        "clipped":speech.audio.iter().filter(|x|x.abs()>=1.).count(),"capped":capped,"chunks":speech.chunks,
        "verified_ms":verified_ms,"load_ms":load_ms,"wall_ms":wall_ms,"rtf":wall_ms/1000./seconds,
        "peak_rss_bytes":super::rss::peak_rss_bytes()})
    );
    Ok(())
}

#[test]
fn rng_does_not_follow_the_inference_device() {
    use clap::Parser;
    use openformosa_rs_runtime::TtsRng;
    let parse = |args: &[&str]| {
        let cli = crate::Options::try_parse_from(
            [
                "openformosa-rs",
                "tts",
                "--model",
                ".",
                "--output",
                "out.wav",
                "--text",
                "早安",
                "--device",
                "metal",
            ]
            .into_iter()
            .chain(args.iter().copied()),
        )?;
        let crate::Command::Tts(opts) = cli.command else {
            unreachable!()
        };
        Ok::<_, clap::Error>(opts.rng)
    };
    assert_eq!(parse(&[]).unwrap(), TtsRng::Cpu);
    assert_eq!(parse(&["--rng", "mps"]).unwrap(), TtsRng::Mps);
    assert!(parse(&["--rng", "metal"]).is_err());
}

#[test]
fn explicit_dit_tiles_require_tensor_ops() {
    use clap::Parser;
    let args = [
        "openformosa-rs",
        "tts",
        "--model",
        ".",
        "--text",
        "早安",
        "--output",
        "voice.wav",
        "--device",
        "metal",
        "--flow-tile",
        "16x32",
    ];
    assert!(crate::Options::try_parse_from(args).is_err());
    assert!(crate::Options::try_parse_from(args.into_iter().chain(["--tensor-ops"])).is_ok());
}

#[test]
fn pcm16_is_mono_and_saturates() -> Result<()> {
    let mut reader = hound::WavReader::new(Cursor::new(pcm16(&[-1., 0., 0.5, 1.])?))?;
    assert_eq!(reader.spec().channels, 1);
    assert_eq!(reader.spec().sample_rate, 48000);
    assert_eq!(
        reader.samples::<i16>().collect::<Result<Vec<_>, _>>()?,
        [-32768, 0, 16384, 32767]
    );
    assert!(pcm16(&[f32::NAN]).is_err());
    Ok(())
}
