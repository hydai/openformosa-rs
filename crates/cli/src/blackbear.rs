use super::{Device, asr::read_audio};
use anyhow::{Context, Result, ensure};
use clap::Args;
use openformosa_rs_runtime::{
    MetalOptions,
    blackbear::{self, Event, Mode, Model, Snapshot},
};
use serde_json::json;
use std::{
    io::{self, Write},
    path::PathBuf,
};

#[derive(Args)]
pub(super) struct Options {
    /// Root of the pinned, authorized FP32 snapshot, including SHA256SUMS and barbet/.
    #[arg(long)]
    model: PathBuf,
    /// PCM16 mono WAV at 16 kHz, or '-' for raw signed little-endian stdin.
    #[arg(long)]
    input: PathBuf,
    #[arg(long,default_value="zh",value_parser=["zh","nan","en","hak","ja","auto"])]
    language: String,
    /// Override the final instruction. The language still selects the acoustic controls.
    #[arg(long, conflicts_with = "hotword")]
    instruction: Option<String>,
    /// Pass a spelling hint to the final decoder. May be repeated.
    #[arg(long)]
    hotword: Vec<String>,
    #[arg(long,default_value_t=448,value_parser=clap::value_parser!(u16).range(1..=448))]
    max_new_tokens: u16,
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,
    /// Enable Metal 4 tiles for compatible matrices.
    #[arg(long)]
    tensor_ops: bool,
    /// Split Barbet KV reduction during Metal decode.
    #[arg(long)]
    split_k: bool,
    /// Read eight KV positions ahead during single-token Metal attention.
    #[arg(long, conflicts_with = "split_k")]
    prefetch_kv: bool,
    /// Experimental INT8 decode MLP. Adds 734 MiB. Transcripts can change.
    #[arg(long, conflicts_with_all=["prefetch_kv","split_k"])]
    int8_mlp: bool,
    /// Reuse exact instruction and audio rows between incremental Metal partials.
    #[arg(long, requires = "stream", conflicts_with_all = ["replay", "int8_mlp", "prefetch_kv", "split_k"])]
    reuse_prefix: bool,
    /// Emit cumulative partials and one replacement final as JSONL (up to 30 s).
    #[arg(long)]
    stream: bool,
    /// Re-encode each complete prefix for comparison with incremental speech.
    #[arg(long, requires = "stream")]
    replay: bool,
}

fn emit(writer: &mut impl Write, event: Event, stream: bool) -> Result<()> {
    if stream {
        let kind = if event.final_text.is_some() {
            "final"
        } else {
            "partial"
        };
        let value = json!({"type":kind,"sequence":event.sequence,"payload":{
            "partial":event.partial,"committed":event.committed,"final":event.final_text,
            "audio_rows":event.audio_rows,"decoder_steps":event.decoder_steps}});
        writeln!(writer, "{value}")?;
        writer.flush()?;
    } else if let Some(text) = event.final_text {
        writeln!(writer, "{text}")?;
    }
    Ok(())
}

pub(super) fn run(args: Options, code: &mut u8) -> Result<()> {
    *code = 2;
    ensure!(
        !(args.tensor_ops
            || args.split_k
            || args.prefetch_kv
            || args.int8_mlp
            || args.reuse_prefix)
            || matches!(args.device, Device::Metal),
        "--tensor-ops, --split-k, --prefetch-kv, --int8-mlp and --reuse-prefix require --device metal"
    );
    ensure!(
        args.instruction
            .as_deref()
            .is_none_or(|s| !s.trim().is_empty()),
        "empty instruction"
    );
    let options = blackbear::Options {
        language: args.language,
        hotwords: args.hotword,
        instruction: args.instruction,
        limit: args.max_new_tokens as usize,
    };
    let mode = if args.replay {
        Mode::Replay
    } else if args.stream {
        Mode::Incremental
    } else {
        Mode::Whole
    };
    *code = 4;
    ensure!(
        !matches!(args.device, Device::Coreml),
        "BlackBear Core ML unavailable"
    );
    *code = 3;
    let snapshot =
        Snapshot::open(&args.model).context("verifying full BlackBear-ASR FP32 snapshot")?;
    *code = 4;
    let model = match args.device {
        Device::Cpu => Model::cpu(snapshot)?,
        Device::Metal if args.reuse_prefix => Model::metal_prefix(snapshot, args.tensor_ops)?,
        Device::Metal if args.int8_mlp => Model::metal_int8(snapshot, args.tensor_ops)?,
        Device::Metal if args.prefetch_kv => Model::metal_prefetch(snapshot, args.tensor_ops)?,
        Device::Metal | Device::Auto => Model::metal(
            snapshot,
            matches!(args.device, Device::Auto),
            MetalOptions {
                tensor_ops: args.tensor_ops,
                split_k: args.split_k,
            },
        )?,
        Device::Coreml => unreachable!(),
    };
    if let Some(reason) = &model.fallback {
        eprintln!("auto fallback to CPU: {reason}")
    }
    eprintln!(
        "encoder={} decoder={} frontend=cpu conditioner=cpu bridge=cpu language={} mode={mode:?}",
        model.backend(),
        model.backend(),
        options.language
    );
    if args.int8_mlp {
        eprintln!("decode_mlp=int8 group=32 prefill=fp32");
    }
    if args.reuse_prefix {
        eprintln!("reuse_prefix=audio final=full");
    }
    *code = 5;
    if mode == Mode::Whole {
        *code = 2;
        let mut pcm = Vec::new();
        read_audio(&args.input, |packet| {
            pcm.try_reserve(packet.len())?;
            pcm.extend_from_slice(packet);
            Ok(())
        })?;
        *code = 5;
        let text = model.transcribe(&pcm, options)?;
        writeln!(io::stdout().lock(), "{text}")?;
        return Ok(());
    }
    let mut session = model.session(options, mode)?;
    let mut stdout = io::stdout().lock();
    *code = 2;
    read_audio(&args.input, |packet| {
        *code = 5;
        for event in session.push(packet)? {
            emit(&mut stdout, event, args.stream)?;
        }
        *code = 2;
        Ok(())
    })?;
    *code = 5;
    emit(&mut stdout, session.finish()?, args.stream)
}

#[test]
fn experimental_decode_kernels_require_metal_and_are_mutually_exclusive() {
    use clap::Parser;
    for option in ["--prefetch-kv", "--int8-mlp", "--reuse-prefix"] {
        let base = [
            "openformosa-rs",
            "blackbear",
            "--model",
            "unused",
            "--input",
            "-",
            option,
            "--stream",
        ];
        let parse = |tail: &[&str]| {
            super::Options::try_parse_from(base.into_iter().chain(tail.iter().copied()))
        };
        assert!(parse(&["--device", "metal"]).is_ok());
        assert!(parse(&["--device", "metal", "--tensor-ops"]).is_ok());
        for other in ["--split-k", "--prefetch-kv", "--int8-mlp", "--reuse-prefix"] {
            if other != option {
                assert!(parse(&["--device", "metal", other]).is_err());
            }
        }
        if option == "--reuse-prefix" {
            assert!(parse(&["--device", "metal", "--replay"]).is_err());
            assert!(super::Options::try_parse_from(&base[..base.len() - 1]).is_err());
        }
        for device in ["auto", "cpu", "coreml"] {
            let super::Command::Blackbear(args) = parse(&["--device", device]).unwrap().command
            else {
                unreachable!()
            };
            let mut code = 0;
            assert!(run(args, &mut code).is_err());
            assert_eq!(code, 2);
        }
    }
}

#[test]
fn final_replaces_committed() -> Result<()> {
    let mut output = Vec::new();
    for (i, committed) in ["大家", "大家好！"].iter().enumerate() {
        emit(
            &mut output,
            Event {
                sequence: i,
                committed: committed.to_string(),
                partial: String::new(),
                final_text: (i == 1).then(|| committed.to_string()),
                audio_rows: 8,
                decoder_steps: 4,
                encoder_timing: Default::default(),
                decoder_timing: Default::default(),
            },
            true,
        )?;
    }
    let lines = std::str::from_utf8(&output)?
        .lines()
        .map(serde_json::from_str::<serde_json::Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(lines.len(), 2);
    assert!(lines[0]["payload"]["final"].is_null());
    assert_eq!(lines[1]["type"], "final");
    assert_eq!(lines[1]["payload"]["final"], "大家好！");
    Ok(())
}
