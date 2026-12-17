use anyhow::Result;
use clap::{Parser, Subcommand};
use openformosa_runtime::Artifact;
use serde_json::json;
use std::{path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(version, about = "Local Barbet Structured SFT inference")]
struct Options {
    #[command(subcommand)]
    command: Command,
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
}

fn execute(code: &mut u8) -> Result<()> {
    let options = Options::parse();
    match options.command {
        Command::Inspect { model, prompt } => {
            *code = 3;
            let artifact = Artifact::open(&model)?;
            let mut info = json!(artifact.inventory);
            if let Some(text) = prompt {
                *code = 2;
                info["input_ids"] = json!(artifact.encode(&text)?);
            }
            println!("{}", serde_json::to_string_pretty(&info)?);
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
