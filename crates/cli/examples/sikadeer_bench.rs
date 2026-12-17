//! Two resident OCR models, identical inputs. Alternate first dispatch on
//! every pair. Keep both warmup and measured observations in the JSONL.
use anyhow::{Result, ensure};
use openformosa_rs_runtime::{
    MetalOptions, sha256,
    sikadeer::{Image, Model, Snapshot, Task},
};
use serde_json::{Value, json};
use std::{
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[cfg(target_os = "macos")]
fn rss() -> Result<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: Darwin fills rusage on success, reporting maximum RSS in bytes.
    unsafe {
        ensure!(
            libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) == 0,
            "getrusage"
        );
        Ok(usage.assume_init().ru_maxrss as u64)
    }
}
#[cfg(not(target_os = "macos"))]
fn rss() -> Result<u64> {
    anyhow::bail!("requires Darwin RSS units")
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(
        args.len() == 5,
        "sikadeer_bench MODEL EXAMPLES REFERENCE_DIR RUN(1|2)"
    );
    let run = args[4].to_string_lossy().parse::<usize>()?;
    ensure!((1..=2).contains(&run), "run must be 1 or 2");
    let read = |file: &str| -> Result<Value> {
        Ok(serde_json::from_slice(&std::fs::read(
            Path::new(&args[3]).join(file),
        )?)?)
    };
    let cards = read("reference.json")?;
    let pages = read("pages.json")?;
    let mut models = vec![];
    for tensor_ops in [run == 2, run == 1] {
        let start = Instant::now();
        let snapshot = Snapshot::open(Path::new(&args[1]))?;
        let model = Model::metal(
            snapshot,
            false,
            MetalOptions {
                split_k: false,
                tensor_ops,
            },
        )?;
        let load_ms = start.elapsed().as_secs_f64() * 1000.;
        models.push((model, tensor_ops, load_ms));
    }
    for mode in ["line", "text", "page"] {
        let name = if mode == "line" { "line" } else { "print" };
        let case = cards["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap();
        let image = Image::open(&Path::new(&args[2]).join(case["file"].as_str().unwrap()))?;
        let rgb = image.rgb_sha256();
        ensure!(rgb == case["rgb"], "fixture RGB");
        let expected = if mode == "page" {
            &pages["cases"][name]
        } else {
            case
        };
        for pair in 0..7 {
            for order in 0..2 {
                let (model, tensor, load_ms) = &models[(pair + order) % 2];
                let unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
                let start = Instant::now();
                let (wall, text, marked, rows) = if mode == "page" {
                    let p = model.page(&image, 2048)?;
                    let wall = start.elapsed().as_secs_f64() * 1000.;
                    ensure!(p.fallback.is_none(), "page fallback");
                    (
                        wall,
                        p.text,
                        p.marked,
                        p.blocks
                            .into_iter()
                            .flat_map(|b| b.lines.into_iter().map(|l| l.reading))
                            .collect::<Vec<_>>(),
                    )
                } else {
                    let r = model.read(
                        &image,
                        if mode == "line" {
                            Task::Line
                        } else {
                            Task::Text
                        },
                        2048,
                    )?;
                    (
                        start.elapsed().as_secs_f64() * 1000.,
                        r.text.clone(),
                        r.marked.clone(),
                        vec![r],
                    )
                };
                let result = sha256(text.as_bytes());
                let marked = sha256(marked.as_bytes());
                ensure!(
                    result == expected["text"]
                        && marked == expected["marked"]
                        && rows.iter().all(|r| r.stop == "eos"),
                    "divergence {mode}"
                );
                let mut vision = 0;
                let mut decoder = 0;
                let mut gpu = 0.;
                for r in &rows {
                    vision += r.metrics.vision.tensor_dispatches;
                    decoder += r.metrics.decoder.tensor_dispatches;
                    gpu += r.metrics.vision.gpu_ms + r.metrics.decoder.gpu_ms;
                }
                println!(
                    "{}",
                    json!({"run":run,"pair":pair,"order":order,"warmup":pair<2,
                    "mode":mode,"device":model.backend(),"tensor":tensor,"load_ms":load_ms,
                    "unix":unix,"wall_ms":wall,"gpu_ms":gpu,"peak_rss":rss()?,
                    "vision_dispatches":vision,"decoder_dispatches":decoder,"rgb":rgb,
                    "lines":rows.len(),"text":result,"marked":marked})
                );
            }
        }
    }
    Ok(())
}
