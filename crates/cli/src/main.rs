use anyhow::{Result, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use openformosa_runtime::{Artifact, EOS, Model, greedy, session_bytes};
use serde_json::json;
use std::{path::PathBuf, process::ExitCode, time::Instant};
mod bench;

#[derive(Parser)]
#[command(version, about = "Local Barbet Structured SFT inference")]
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
    /// Upper bound for mapped weights, expanded weights and working tensors (MiB).
    #[arg(long, default_value_t = 8192)]
    budget_mib: usize,
}

#[derive(Subcommand)]
enum Command {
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
    },
}

impl Inference {
    fn prepare(&self, artifact: Artifact, capacity: usize, code: &mut u8) -> Result<Model> {
        *code = 2;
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
            Device::Metal | Device::Auto => {
                Model::metal(artifact, matches!(self.device, Device::Auto))?
            }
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
    let start = Instant::now();
    *code = 3;
    match options.command {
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
            let input = if chat {
                format!("<s><|user_channel|>{prompt}\n<|assistant_channel|>")
            } else {
                prompt
            };
            let ids = artifact.encode(&input)?;
            ensure!(!ids.is_empty(), "empty prompt after tokenization");
            let capacity = ids.len().saturating_add(max_new_tokens - 1);
            let model = args.prepare(artifact, capacity, code)?;
            let mut session = model.session(capacity, args.chunk)?;
            let mut logits = session.push(&ids)?;
            let mut generated = Vec::new();
            for step in 0..max_new_tokens {
                let id = greedy(&logits)?;
                if id == EOS {
                    break;
                }
                generated.push(id);
                if step + 1 < max_new_tokens {
                    logits = session.push(&[id])?;
                }
            }
            session.finish()?;
            println!("{}", model.artifact.decode(&generated, true)?);
        }
        Command::Bench {
            args,
            warmup,
            runs,
            verify,
            logits_dir,
            ..
        } => {
            *code = 2;
            ensure!(
                runs > 0 || verify,
                "use --verify or specify at least one run"
            );
            *code = 3;
            let artifact = Artifact::open(&args.model)?;
            let load_ms = start.elapsed().as_secs_f64() * 1000.;
            let model = args.prepare(artifact, 1151, code)?;
            let ready_ms = start.elapsed().as_secs_f64() * 1000.;
            let info = json!({"requested":format!("{:?}",args.device),"device":model.backend,"fallback":model.fallback,"chunk":args.chunk,"load_ms":load_ms,"ready_ms":ready_ms,"compile_ms":model.compile_ms,"convert_ms":ready_ms-load_ms-model.compile_ms});
            bench::run(
                &model,
                args.chunk,
                info,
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
            eprintln!("openformosa: {e:#}");
            ExitCode::from(code)
        }
    }
}
