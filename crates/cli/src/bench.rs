use anyhow::{Context, Result, ensure};
use openformosa_runtime::{Model, Session, greedy};
use serde_json::{Value, json};
use std::{
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const FIXTURE: &str = include_str!("../../../tests/fixtures/barbet-1024-128.json");

fn compare(values: &[f32], oracle: &Value) -> Result<Value> {
    let count: usize = oracle["shape"]
        .as_array()
        .context("missing shape")?
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .product();
    ensure!(
        values.len() == count && values.iter().all(|x| x.is_finite()),
        "invalid checkpoint"
    );
    let mean = values.iter().map(|v| *v as f64).sum::<f64>() / count as f64;
    let rms = (values.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / count as f64).sqrt();
    let mut errors = Vec::new();
    for (field, start) in [("first_8", 0), ("last_8", count - 8)] {
        for i in 0..8 {
            let want = oracle[field][i].as_f64().unwrap();
            let delta = (values[start + i] as f64 - want).abs();
            errors.push((delta, start + i, delta > 1e-5 + 1e-4 * want.abs()));
        }
    }
    let max = errors.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    Ok(
        json!({"edge_max_abs":max.0,"at":max.1,"edge_over":errors.iter().filter(|e|e.2).count(),
        "mean_delta":mean-oracle["mean"].as_f64().unwrap(),"rms_delta":rms-oracle["rms"].as_f64().unwrap()}),
    )
}

fn sample(
    s: &Session<'_>,
    logits: &[f32],
    step: usize,
    want: &Value,
    dir: Option<&Path>,
) -> Result<Value> {
    ensure!(s.position() == want["tokens_seen"], "wrong cache position");
    let mut data = s.checkpoint()?;
    data.insert("logits".into(), logits.to_vec());
    let mut results = json!({});
    for (name, values) in data {
        results[&name] = compare(
            &values,
            want.pointer(&format!("/{name}"))
                .context("missing reference")?,
        )?;
    }
    if let Some(dir) = dir {
        let bytes = std::fs::read(dir.join(format!("logits-{step}.f32le")))?;
        ensure!(
            bytes.len() == 4 * logits.len()
                && openformosa_runtime::sha256(&bytes) == want["logits"]["sha256_f32le"],
            "wrong reference logits at step {step}"
        );
        let mut max = (0., 0);
        let mut over = 0;
        let mut squared = 0.;
        for (i, b) in bytes.chunks_exact(4).enumerate() {
            let reference = f32::from_le_bytes(b.try_into()?) as f64;
            ensure!(reference.is_finite(), "invalid reference");
            let delta = (logits[i] as f64 - reference).abs();
            if delta > max.0 {
                max = (delta, i);
            }
            if delta > 1e-5 + 1e-4 * reference.abs() {
                over += 1;
            }
            squared += delta * delta;
        }
        results["full_logits"] = json!({"max_abs":max.0,"at":max.1,"over":over,"rmse":(squared/logits.len() as f64).sqrt()});
    }
    Ok(results)
}

pub fn run(
    model: &Model,
    chunk: usize,
    info: Value,
    warmup: u32,
    runs: u32,
    verify: bool,
    dir: Option<&Path>,
) -> Result<()> {
    let fixture: Value = serde_json::from_str(FIXTURE)?;
    let inputs: Vec<u32> = serde_json::from_value(fixture["input_ids"].clone())?;
    let expected: Vec<u32> = serde_json::from_value(fixture["output_ids"].clone())?;
    let mut s = model.session(1151, chunk)?;
    let run_id = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    println!(
        "{}",
        json!({"type":"setup","run_id":run_id,"info":info,"case":fixture["case"],"precision":"fp32"})
    );
    let phases = [
        ("verify", u32::from(verify)),
        ("warmup", warmup),
        ("measure", runs),
    ];
    for (phase, repeats) in phases {
        for repeat in 0..repeats {
            s.reset();
            let mut checkpoints = json!({});
            let mut trace = Vec::new();
            let mut ids = Vec::with_capacity(128);
            let start = Instant::now();
            let mut logits = s.push(&inputs)?;
            let prefill = start.elapsed().as_secs_f64();
            let mut ttft = 0.;
            for step in 1..=128 {
                let id = greedy(&logits)?;
                ids.push(id);
                if step == 1 {
                    ttft = start.elapsed().as_secs_f64();
                }
                if phase == "verify" {
                    let top = logits[id as usize];
                    let second = logits
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != id as usize)
                        .map(|(_, v)| *v)
                        .fold(f32::NEG_INFINITY, f32::max);
                    let logp = -logits
                        .iter()
                        .map(|x| ((*x - top) as f64).exp())
                        .sum::<f64>()
                        .ln();
                    let oracle = &fixture["trace"][step - 1];
                    trace.push(json!([
                        step,
                        id,
                        logp,
                        logp - oracle[3].as_f64().unwrap(),
                        top - second
                    ]));
                    if let Some(want) = fixture["checkpoints"].get(step.to_string()) {
                        checkpoints[step.to_string()] = sample(&s, &logits, step, want, dir)?;
                    }
                }
                if step < 128 {
                    logits = s.push(&[id])?;
                }
            }
            let total = start.elapsed().as_secs_f64();
            s.finish()?;
            let divergence = ids
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .map(|i| i + 1);
            let mut row = json!({"type":phase,"run_id":run_id,"repeat":repeat+1,"ids":ids,"first_divergence":divergence});
            if phase == "verify" {
                row["checkpoints"] = checkpoints;
                row["trace"] = json!(trace);
            } else {
                row["timing"] = json!({"prefill_tps":1024./prefill,"ttft_ms":ttft*1000.,"decode_tps":127./(total-ttft),"total_ms":total*1000.,"metal":s.timing()});
            }
            println!("{row}");
            ensure!(divergence.is_none(), "greedy divergence at {divergence:?}");
        }
    }
    Ok(())
}
