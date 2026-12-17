use super::Device;
use anyhow::{Context, Result, ensure};
use clap::Args;
use openformosa_rs_runtime::{
    flash::{
        CAPACITY, CHUNK, Event, Frontend, MELS, MetalOptions, Model, PreparedMetal, SAMPLE_RATE,
        Snapshot,
    },
    sha256,
};
use serde_json::json;
use std::{
    fs::File,
    io::{self, BufReader, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Args)]
pub(super) struct Options {
    /// Local FP32 snapshot containing the pinned manifest, config, tokenizer and weights.
    #[arg(long, required_unless_present = "features_only")]
    model: Option<PathBuf>,
    /// PCM16 mono WAV at 16 kHz, or '-' for raw signed little-endian stdin.
    #[arg(long)]
    input: PathBuf,
    #[arg(long,default_value="zh",value_parser=["zh","nan","en","hak","ja","auto"])]
    language: String,
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,
    /// Emit committed suffixes and one final transcript as JSON lines.
    #[arg(long)]
    stream: bool,
    /// Require Metal 4 FP32 tiles on compatible shapes instead of automatic selection.
    #[arg(long)]
    tensor_ops: bool,
    /// Force ordinary Metal even when Metal 4 is available.
    #[arg(long, conflicts_with = "tensor_ops")]
    no_tensor_ops: bool,
    /// Allocate a full Flash workspace per session and recompute the language prompt.
    #[arg(long)]
    no_workspace_cache: bool,
    /// Copy scores to the CPU for greedy CTC selection.
    #[arg(long)]
    cpu_argmax: bool,
    /// Complete snapshot verification before starting Metal setup.
    #[arg(long)]
    serial_load: bool,
    /// Inspect up to 286720 samples with the CPU frontend. No weights or transcription.
    #[arg(long,conflicts_with_all=["model","stream","tensor_ops","no_tensor_ops","no_workspace_cache","cpu_argmax","serial_load","language","device"])]
    features_only: bool,
}

fn raw(mut src: impl Read, mut consume: impl FnMut(&[i16]) -> Result<()>) -> Result<()> {
    let mut bytes = [0u8; 2 * CHUNK];
    let mut pcm = [0i16; CHUNK];
    let mut filled = 0;
    loop {
        let n = match src.read(&mut bytes[filled..]) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            value => value?,
        };
        filled += n;
        if filled == bytes.len() || n == 0 {
            ensure!(filled.is_multiple_of(2), "truncated PCM16 sample on stdin");
            for (dst, b) in pcm.iter_mut().zip(bytes[..filled].as_chunks::<2>().0) {
                *dst = i16::from_le_bytes(*b);
            }
            if filled > 0 {
                consume(&pcm[..filled / 2])?;
            }
            if n == 0 {
                return Ok(());
            }
            filled = 0;
        }
    }
}

fn wave(src: impl Read, mut consume: impl FnMut(&[i16]) -> Result<()>) -> Result<()> {
    let mut reader = hound::WavReader::new(src).context("invalid WAV header")?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1
            && spec.sample_rate == SAMPLE_RATE as u32
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected 16 kHz mono PCM16 WAV, got {spec:?}"
    );
    let mut batch = Vec::with_capacity(CHUNK);
    for sample in reader.samples::<i16>() {
        // Match soundfile -> float32 and load_audio()'s truncating conversion.
        batch.push((sample.context("invalid WAV data")? as f32 / 32768. * 32767.) as i16);
        if batch.len() == CHUNK {
            consume(&batch)?;
            batch.clear();
        }
    }
    if !batch.is_empty() {
        consume(&batch)?;
    }
    Ok(())
}

pub(super) fn read_audio(path: &Path, consume: impl FnMut(&[i16]) -> Result<()>) -> Result<()> {
    if path == Path::new("-") {
        raw(io::stdin().lock(), consume)
    } else {
        wave(
            BufReader::new(
                File::open(path).with_context(|| format!("opening {}", path.display()))?,
            ),
            consume,
        )
    }
}

fn inspect(input: &Path) -> Result<()> {
    let mut pcm = vec![];
    read_audio(input, |chunk| {
        ensure!(
            pcm.len() + chunk.len() <= CAPACITY,
            "--features-only supports at most {CAPACITY} samples"
        );
        pcm.extend_from_slice(chunk);
        Ok(())
    })?;
    let f = Frontend::default().extract(&pcm)?;
    let waveform = pcm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let mel = f
        .mel
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let report = json!({"type":"features","sample_rate":SAMPLE_RATE,"samples":pcm.len(),
        "samples_24k":f.samples_24k,"pcm_i16_sha256":sha256(&waveform),
        "mel_shape":[f.frames.len(),MELS],"mel_f32le_sha256":sha256(&mel),
        "encoder_frames":f.encoder_frames().count(),
        "eof_frames":f.encoder_frames().filter(|f|f.chunk>pcm.len()/CHUNK).count()});
    writeln!(io::stdout().lock(), "{report}")?;
    Ok(())
}

fn output(writer: &mut impl Write, event: Event, stream: bool) -> Result<()> {
    if stream {
        let row = json!({"sequence":event.sequence,"type":if event.is_final{"final"}else{"committed"},
             "payload":{"text":event.text,"frames":event.frame_ids.len()}});
        writeln!(writer, "{row}")?;
        writer.flush()?;
    } else if event.is_final {
        writeln!(writer, "{}", event.text)?;
    }
    Ok(())
}

pub(super) fn run(args: Options, code: &mut u8) -> Result<()> {
    *code = 2;
    if args.features_only {
        return inspect(&args.input);
    }
    ensure!(
        !args.tensor_ops || matches!(args.device, Device::Metal),
        "--tensor-ops requires --device metal"
    );
    ensure!(
        !args.no_tensor_ops || matches!(args.device, Device::Metal | Device::Auto),
        "--no-tensor-ops requires --device auto or metal"
    );
    let dir = args.model.context("missing --model")?;
    *code = 4;
    ensure!(
        !matches!(args.device, Device::Coreml),
        "Flash Core ML unavailable, use cpu or metal"
    );
    *code = 3;
    let verify = || Snapshot::open(&dir).context("verifying local Flash FP32 snapshot");
    let model = match args.device {
        Device::Cpu => {
            let snapshot = verify()?;
            *code = 4;
            Model::cpu(snapshot)?
        }
        Device::Metal | Device::Auto => std::thread::scope(|scope| {
            let options = MetalOptions {
                reuse_workspace: !args.no_workspace_cache,
                gpu_argmax: !args.cpu_argmax,
                tensor_ops: (args.tensor_ops || args.no_tensor_ops).then_some(args.tensor_ops),
            };
            // Keep the Metal device on this thread. Failure to start a verifier
            // only disables overlap and never bypasses snapshot validation.
            let (snapshot, prepared) = if !args.serial_load
                && let Ok(task) = std::thread::Builder::new().spawn_scoped(scope, verify)
            {
                let prepared = PreparedMetal::new(options);
                let snapshot = task
                    .join()
                    .map_err(|_| anyhow::anyhow!("Flash snapshot verifier panicked"))??;
                (snapshot, prepared)
            } else {
                (verify()?, PreparedMetal::new(options))
            };
            *code = 4;
            prepared.load(snapshot, matches!(args.device, Device::Auto))
        })?,
        Device::Coreml => unreachable!(),
    };
    if let Some(reason) = &model.fallback {
        eprintln!("auto fallback to CPU: {reason}");
    }
    if let Some(reason) = &model.tensor_fallback {
        eprintln!("using ordinary Metal: {reason}");
    }
    eprintln!(
        "device={} language={} tensor_ops={}",
        model.backend, args.language, model.tensor_ops
    );
    *code = 5;
    let mut session = model.session(&args.language)?;
    let mut stdout = io::stdout().lock();
    *code = 2;
    let mut single_pass = !args.stream && args.input != Path::new("-");
    let mut pending = vec![];
    read_audio(&args.input, |pcm| {
        if single_pass && pending.len() + pcm.len() <= CAPACITY {
            pending.extend_from_slice(pcm);
            return Ok(());
        }
        *code = 5;
        if single_pass {
            session.push(&pending)?;
            pending = vec![];
            single_pass = false;
        }
        for event in session.push(pcm)? {
            output(&mut stdout, event, args.stream)?;
        }
        *code = 2;
        Ok(())
    })?;
    *code = 5;
    let event = if single_pass {
        session.transcribe(&pending)?
    } else {
        session.finish()?
    };
    output(&mut stdout, event, args.stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn flash_switches_are_independent() {
        use clap::Parser;
        #[derive(Parser)]
        struct Parse {
            #[command(flatten)]
            opts: Options,
        }
        let parse = |flags: &[&str]| {
            Parse::try_parse_from(
                [
                    "asr", "--input", "-", "--model", "local", "--device", "metal",
                ]
                .into_iter()
                .chain(flags.iter().copied()),
            )
        };
        let defaults = parse(&[]).unwrap().opts;
        assert!(
            !defaults.no_tensor_ops
                && !defaults.tensor_ops
                && !defaults.cpu_argmax
                && !defaults.no_workspace_cache
                && !defaults.serial_load
        );
        let plain = parse(&[
            "--no-tensor-ops",
            "--cpu-argmax",
            "--no-workspace-cache",
            "--serial-load",
        ])
        .unwrap()
        .opts;
        assert!(
            plain.no_tensor_ops
                && plain.cpu_argmax
                && plain.no_workspace_cache
                && plain.serial_load
        );
        assert!(parse(&["--tensor-ops", "--no-tensor-ops"]).is_err());
    }

    #[test]
    fn input_contract() -> Result<()> {
        let samples = [-32768i16, -100, -1, 0, 1, 100, 32767];
        let bytes = samples
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect::<Vec<_>>();
        let mut result = vec![];
        raw(bytes[..1].chain(&bytes[1..]), |x| {
            result.extend_from_slice(x);
            Ok(())
        })?;
        assert_eq!(result, samples);
        assert!(raw(&bytes[1..], |_| Ok(())).is_err());
        let mut data = Cursor::new(vec![]);
        let mut w = hound::WavWriter::new(
            &mut data,
            hound::WavSpec {
                channels: 1,
                sample_rate: 16000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        for n in samples {
            w.write_sample(n)?;
        }
        w.finalize()?;
        let mut file = data.into_inner();
        result.clear();
        wave(file.as_slice(), |x| {
            result.extend_from_slice(x);
            Ok(())
        })?;
        assert_eq!(result, [-32767, -99, 0, 0, 0, 99, 32766]);
        assert!(wave(&file[..file.len() - 1], |_| Ok(())).is_err());
        file[24..28].copy_from_slice(&8000u32.to_le_bytes());
        assert!(wave(file.as_slice(), |_| Ok(())).is_err());
        Ok(())
    }
    #[test]
    fn jsonl_does_not_duplicate_text() -> Result<()> {
        let mut out = vec![];
        for (sequence, text) in ["甲", "乙", "甲乙"].iter().enumerate() {
            output(
                &mut out,
                Event {
                    sequence,
                    is_final: sequence == 2,
                    text: text.to_string(),
                    frame_ids: vec![],
                    ids: vec![],
                    timing: Default::default(),
                },
                true,
            )?;
        }
        let lines = String::from_utf8(out)?;
        let events = lines
            .lines()
            .map(serde_json::from_str::<serde_json::Value>)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(events[0]["type"], "committed");
        assert_eq!(events[1]["payload"]["text"], "乙");
        assert_eq!(events[2]["type"], "final");
        assert_eq!(events[2]["sequence"], 2);
        assert_eq!(events[2]["payload"]["text"], "甲乙");
        Ok(())
    }
}
