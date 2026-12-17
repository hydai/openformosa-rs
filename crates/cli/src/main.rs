use anyhow::{Result, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use openformosa_rs_runtime::{Artifact, Model, session_bytes};
use serde_json::json;
use std::{path::PathBuf, process::ExitCode, time::Instant};
mod asr;
mod bench;
mod blackbear;
mod bluemagpie;
mod rss;
#[cfg(feature = "ocr")]
mod sikadeer;
mod tts_v2;

fn rng_parser() -> impl clap::builder::TypedValueParser<Value = openformosa_rs_runtime::TtsRng> {
    use clap::builder::{PossibleValuesParser, TypedValueParser};
    use openformosa_rs_runtime::TtsRng;
    PossibleValuesParser::new(["cpu", "mps"]).map(|s| match s.as_str() {
        "cpu" => TtsRng::Cpu,
        "mps" => TtsRng::Mps,
        _ => unreachable!(),
    })
}

#[derive(Parser)]
#[command(
    version,
    about = "Native Barbet generation, BlackBear speech recognition and BlueMagpie V1/V2 speech synthesis"
)]
struct Options {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
enum Device {
    Auto,
    Cpu,
    Metal,
    Coreml,
}

#[derive(Args)]
struct Inference {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,
    #[arg(long, default_value_t = 256)]
    chunk: usize,
    /// Experimental parallel reduction across KV blocks during Metal decode.
    #[arg(long)]
    split_k: bool,
    /// Experimental Metal 4 FP32 matrix tiles for prefill.
    #[arg(long)]
    tensor_ops: bool,
    /// Upper bound for mapped weights, expanded weights and working tensors per model (MiB).
    #[arg(long, default_value_t = 8192)]
    budget_mib: usize,
}

#[derive(Subcommand)]
enum Command {
    /// BlueMagpie V1 text to 48 kHz PCM16 WAV (experimental).
    Tts(bluemagpie::Options),
    /// Native BlueMagpie V2 Mandarin, Taiwanese and English to watermarked 16 kHz WAV.
    #[command(name = "tts-v2")]
    TtsV2(tts_v2::Options),
    /// SikaDeer OCR with optional line and form checks (experimental).
    #[cfg(feature = "ocr")]
    Ocr(sikadeer::Options),
    /// Stream 16 kHz mono PCM through BlackBear-Flash, or check the audio frontend.
    Asr(asr::Options),
    /// Full BlackBear-ASR, including the task-specific Barbet decoder (experimental).
    Blackbear(blackbear::Options),
    /// Verify the pinned snapshot and report tensor and cache sizes.
    Inspect {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: Option<String>,
    },
    /// Greedy completion. Raw text by default, or one user chat turn with --chat.
    Run {
        #[command(flatten)]
        args: Inference,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_new_tokens: usize,
        #[arg(long)]
        chat: bool,
    },
    /// Reproduce the fixed Phase 0 workload without stopping at EOS.
    Bench {
        #[command(flatten)]
        args: Inference,
        #[arg(long,default_value="text-1024-128",value_parser=["text-1024-128"])]
        case: String,
        #[arg(long, default_value_t = 2)]
        warmup: u32,
        #[arg(long, default_value_t = 5)]
        runs: u32,
        /// Collect layer and probability comparisons in an extra untimed run.
        #[arg(long)]
        verify: bool,
        #[arg(long, requires = "verify")]
        logits_dir: Option<PathBuf>,
        /// Keep a second model resident and alternate A/B order each round.
        #[arg(long,value_parser=["cpu","serial","simd"])]
        compare: Option<String>,
    },
}

impl Inference {
    fn prepare(&self, artifact: Artifact, capacity: usize, code: &mut u8) -> Result<Model> {
        *code = 2;
        ensure!(
            !(self.split_k || self.tensor_ops) || matches!(self.device, Device::Metal),
            "kernel flags require --device metal"
        );
        let session = session_bytes(capacity, self.chunk)?;
        let bytes =
            artifact.inventory.mapped_bytes + artifact.inventory.fp32_weight_bytes + session;
        *code = 5;
        ensure!(
            bytes <= self.budget_mib.saturating_mul(1 << 20),
            "estimated tensors {bytes} bytes exceed --budget-mib {}, reduce context/chunk or increase budget",
            self.budget_mib
        );
        *code = 4;
        let model = match self.device {
            Device::Cpu => Model::cpu(artifact)?,
            Device::Metal | Device::Auto => Model::metal(
                artifact,
                matches!(self.device, Device::Auto),
                openformosa_rs_runtime::MetalOptions {
                    split_k: self.split_k,
                    tensor_ops: self.tensor_ops,
                },
            )?,
            _ => anyhow::bail!("unsupported device {:?}, use cpu", self.device),
        };
        if let Some(reason) = &model.fallback {
            eprintln!("auto fallback to CPU: {reason}");
        }
        eprintln!("device={} estimated_bytes={bytes}", model.backend);
        *code = 5;
        Ok(model)
    }
}

fn execute(code: &mut u8) -> Result<()> {
    let options = Options::parse();

    *code = 3;
    match options.command {
        #[cfg(feature = "ocr")]
        Command::Ocr(args) => sikadeer::run(args, code)?,
        Command::Tts(args) => bluemagpie::run(args, code)?,
        Command::TtsV2(args) => tts_v2::run(args, code)?,
        Command::Asr(args) => asr::run(args, code)?,
        Command::Blackbear(args) => blackbear::run(args, code)?,
        Command::Inspect { model, prompt } => {
            let artifact = Artifact::open(&model)?;
            let mut info = json!(artifact.inventory);
            if let Some(text) = prompt {
                *code = 2;
                info["input_ids"] = json!(artifact.encode(&text)?);
            }
            println!("{}", serde_json::to_string_pretty(&info)?);
        }
        Command::Run {
            args,
            prompt,
            max_new_tokens,
            chat,
        } => {
            let artifact = Artifact::open(&args.model)?;
            *code = 2;
            ensure!(
                !prompt.is_empty() && max_new_tokens > 0,
                "prompt and token limit must be nonempty"
            );
            let ids = artifact.prompt(&prompt, chat)?;
            ensure!(!ids.is_empty(), "empty prompt after tokenization");
            let capacity = ids.len().saturating_add(max_new_tokens - 1);
            let model = args.prepare(artifact, capacity, code)?;
            let mut session = model.session(capacity, args.chunk)?;
            let generated = session.generate(&ids, max_new_tokens)?;
            println!("{}", model.artifact.decode(&generated, true)?);
        }
        Command::Bench {
            mut args,
            warmup,
            runs,
            verify,
            logits_dir,
            compare,
            ..
        } => {
            *code = 2;
            ensure!(
                runs > 0 || verify,
                "use --verify or specify at least one run"
            );
            ensure!(
                compare.is_none() || matches!(args.device, Device::Metal),
                "--compare requires --device metal"
            );
            ensure!(
                compare.as_deref() != Some("serial") || args.split_k,
                "--compare serial requires --split-k"
            );
            ensure!(
                compare.as_deref() != Some("simd") || args.tensor_ops,
                "--compare simd requires --tensor-ops"
            );
            let mut targets = Vec::new();
            for index in 0..=usize::from(compare.is_some()) {
                if index == 1 {
                    match compare.as_deref() {
                        Some("serial") => args.split_k = false,
                        Some("simd") => args.tensor_ops = false,
                        _ => {
                            args.device = Device::Cpu;
                            args.split_k = false;
                            args.tensor_ops = false;
                        }
                    }
                }
                *code = 3;
                let start = Instant::now();
                let artifact = Artifact::open(&args.model)?;
                let load_ms = start.elapsed().as_secs_f64() * 1000.;
                let model = args.prepare(artifact, 1151, code)?;
                let ready_ms = start.elapsed().as_secs_f64() * 1000.;
                let info = json!({"requested":format!("{:?}",args.device),"device":model.backend,"fallback":model.fallback,"chunk":args.chunk,"split_k":args.split_k,"tensor_ops":args.tensor_ops,"load_ms":load_ms,"ready_ms":ready_ms,"compile_ms":model.compile_ms,"convert_ms":ready_ms-load_ms-model.compile_ms});
                targets.push((model, info));
            }
            bench::run(
                &targets,
                args.chunk,
                warmup,
                runs,
                verify,
                logits_dir.as_deref(),
            )?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut code = 5;
    match execute(&mut code) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{name}: {e:#}", name = env!("CARGO_PKG_NAME"));
            ExitCode::from(code)
        }
    }
}
