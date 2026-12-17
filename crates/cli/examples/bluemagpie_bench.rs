//! Warm V1 A/B. Keep weights resident, alternate dispatch order, and
//! compute hashes only after each timed request has returned all PCM.
use anyhow::{Result, ensure};
use openformosa_rs_runtime::{
    bluemagpie::{Model, Options, SAMPLE_RATE, Snapshot},
    sha256,
};
use serde_json::{Value, json};
use std::{
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
#[path = "../src/rss.rs"]
mod rss;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(args.len() == 3, "bluemagpie_bench MODEL RUN(1|2)");
    let run = args[2].to_string_lossy().parse::<usize>()?;
    ensure!(matches!(run, 1 | 2), "expected run 1 or 2");
    let reference: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/bluemagpie/v1/reference.json"
    ))?;
    let case = &reference["cases"][0];
    let text = case["text"].as_str().unwrap();
    let options = Options {
        max_patches: case["max"].as_u64().unwrap() as _,
        ..Options::default()
    };
    ensure!(
        case["name"] == "plain"
            && case["speaker"] == false
            && case["steps"] == options.steps
            && reference["seed"] == options.seed,
        "benchmark fixture"
    );
    let mut models = vec![];
    for tensor in [run == 2, run == 1] {
        let start = Instant::now();
        let snapshot = Snapshot::open(Path::new(&args[1]))?;
        let verified_ms = start.elapsed().as_secs_f64() * 1000.;
        let model = Model::metal(snapshot, false, tensor)?;
        models.push((
            model,
            tensor,
            verified_ms,
            start.elapsed().as_secs_f64() * 1000.,
        ));
    }
    for pair in 0..7 {
        for order in 0..2 {
            let (model, tensor, verified_ms, load_ms) = &models[(pair + order) % 2];
            let unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
            let start = Instant::now();
            let speech = model.speak(text, None, options)?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.;
            let m = &speech.chunks[0];
            ensure!(
                speech.chunks.len() == 1
                    && case["reason"] == m.reason
                    && case["generated"] == m.patches,
                "stop changed"
            );
            let pcm: Vec<_> = speech
                .audio
                .iter()
                .copied()
                .flat_map(f32::to_le_bytes)
                .collect();
            let rtf = wall_ms / 1000. * f64::from(SAMPLE_RATE) / speech.audio.len() as f64;
            println!(
                "{}",
                json!({"run":run,"unix":unix,"pair":pair,"order":order,"warmup":pair<2,
                "backend":model.backend,"tensor_ops":tensor,"verified_ms":verified_ms,"load_ms":load_ms,
                "case":case["name"],"text_sha256":sha256(text.as_bytes()),"peak_rss_bytes":rss::peak_rss_bytes(),
                "audio_sha256":sha256(&pcm),"wall_ms":wall_ms,"rtf":rtf,"metrics":m})
            );
        }
    }
    Ok(())
}
