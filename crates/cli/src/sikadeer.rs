use crate::{Args, Device, PathBuf, Result, ValueEnum, ensure, json};
use openformosa_rs_runtime::{
    MetalOptions,
    sikadeer::{Image, Model, Snapshot, Task},
};
use std::time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Mode {
    /// Read blocks in order, checking each line with CTC.
    Page,
    /// Read a horizontal line and retain both candidates.
    Line,
    /// Pool CTC over the horizontal axis for a vertical line.
    Vertical,
    /// Check whole-image key/value predictions against page lines.
    Kv,
    /// One whole-image prompt without line segmentation.
    Text,
    /// Raw Markdown prompt.
    Markdown,
    /// Raw region JSON prompt, with no schema or line checks.
    Json,
}

#[derive(Args)]
pub struct Options {
    #[arg(long)]
    model: PathBuf,
    /// Local JPEG or PNG.
    #[arg(long)]
    input: PathBuf,
    #[arg(long, value_enum, default_value = "page")]
    task: Mode,
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,
    /// Additional token cap, per prompt or line.
    #[arg(long, default_value_t = 2048)]
    max_new_tokens: usize,
    #[arg(long)]
    tensor_ops: bool,
    #[arg(long)]
    split_k: bool,
    /// Use scalar exponentials in CPU vision attention for comparison.
    #[arg(long)]
    scalar_exp: bool,
}

pub fn run(args: Options, code: &mut u8) -> Result<()> {
    *code = 2;
    ensure!(
        (1..=2048).contains(&args.max_new_tokens),
        "--max-new-tokens must be in 1..=2048"
    );
    ensure!(
        !(args.tensor_ops || args.split_k) || matches!(args.device, Device::Metal),
        "kernel flags require --device metal"
    );
    ensure!(
        !args.scalar_exp || matches!(args.device, Device::Cpu),
        "--scalar-exp requires --device cpu"
    );
    let image = Image::open(&args.input)?;
    *code = 4;
    ensure!(
        !matches!(args.device, Device::Coreml),
        "SikaDeer has no Core ML backend"
    );
    *code = 3;
    let start = Instant::now();
    let snapshot = Snapshot::open(&args.model)?;
    *code = 4;
    let model = match args.device {
        Device::Cpu => Model::cpu_with_vector_exp(snapshot, !args.scalar_exp)?,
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
    eprintln!(
        "device={} load_ms={:.2}",
        model.backend(),
        start.elapsed().as_secs_f64() * 1000.
    );
    if let Some(reason) = &model.fallback {
        eprintln!("auto fallback to CPU: {reason}");
    }
    *code = 5;
    let limit = args.max_new_tokens;
    let out = match args.task {
        Mode::Page => serde_json::to_value(model.page(&image, limit)?)?,
        Mode::Kv => serde_json::to_value(model.form(&image, limit)?)?,
        mode => {
            let task = match mode {
                Mode::Line => Task::Line,
                Mode::Vertical => Task::Vertical,
                Mode::Text => Task::Text,
                Mode::Markdown => Task::Markdown,
                Mode::Json => Task::Json,
                _ => unreachable!(),
            };
            serde_json::to_value(model.read(&image, task, limit)?)?
        }
    };
    println!(
        "{}",
        json!({"device":model.backend(),"fallback":model.fallback,"output":out})
    );
    Ok(())
}
