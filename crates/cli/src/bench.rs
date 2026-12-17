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
        for (i, b) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let reference = f32::from_le_bytes(*b) as f64;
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

#[cfg(target_os = "macos")]
fn peak_rss_bytes() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes the supplied struct on success. Darwin reports bytes.
    unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) == 0 {
            Some(usage.assume_init().ru_maxrss as u64)
        } else {
            None
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn peak_rss_bytes() -> Option<u64> {
    None
}

pub fn run(
    targets: &[(Model, Value)],
    chunk: usize,
    warmup: u32,
    runs: u32,
    verify: bool,
    dir: Option<&Path>,
) -> Result<()> {
    let fixture: Value = serde_json::from_str(FIXTURE)?;
    let inputs: Vec<u32> = serde_json::from_value(fixture["input_ids"].clone())?;
    let expected: Vec<u32> = serde_json::from_value(fixture["output_ids"].clone())?;
    let mut sessions = targets
        .iter()
        .map(|(model, _)| model.session(1151, chunk))
        .collect::<Result<Vec<_>>>()?;
    let info = targets.iter().map(|(_, info)| info).collect::<Vec<_>>();
    let executable_hash = openformosa_runtime::sha256(&std::fs::read(std::env::current_exe()?)?);
    let run_id = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    println!(
        "{}",
        json!({
            "type":"setup","schema":1,"run_id":run_id,"targets":info,"case":fixture["case"],
            "executable_sha256":executable_hash,"fixture_sha256":openformosa_runtime::sha256(FIXTURE.as_bytes()),
            "precision":"fp32","warmup":warmup,"runs":runs,"verify":verify,
            "trace_columns":["step","id","logp","logp_delta","top2_margin"]
        })
    );
    let phases = [
        ("verify", u32::from(verify)),
        ("warmup", warmup),
        ("measure", runs),
    ];
    for (phase, repeats) in phases {
        for repeat in 0..repeats {
            for n in 0..sessions.len() {
                let index = if repeat % 2 == 0 {
                    n
                } else {
                    sessions.len() - 1 - n
                };
                let s = &mut sessions[index];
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
                            checkpoints[step.to_string()] = sample(s, &logits, step, want, dir)?;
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
                let mut row = json!({"type":phase,"target":index,"run_id":run_id,"repeat":repeat+1,"ids":ids,"first_divergence":divergence});
                if phase == "verify" {
                    row["checkpoints"] = checkpoints;
                    row["trace"] = json!(trace);
                } else {
                    let metal = targets[index]
                        .0
                        .backend
                        .starts_with("metal:")
                        .then(|| s.timing());
                    row["timing"] = json!({"prefill_tps":1024./prefill,"ttft_ms":ttft*1000.,"decode_tps":127./(total-ttft),"total_ms":total*1000.,"metal":metal});
                }
                row["process_peak_rss_bytes"] = json!(peak_rss_bytes());
                println!("{row}");
                ensure!(divergence.is_none(), "greedy divergence at {divergence:?}");
                if phase == "verify" {
                    for step in ["1", "2", "128"] {
                        let checkpoint = &row["checkpoints"][step];
                        for (name, stats) in checkpoint.as_object().context("missing checkpoint")? {
                            if name == "full_logits" {
                                ensure!(
                                    stats["max_abs"].as_f64().is_some_and(|x| x <= 1e-4)
                                        && stats["rmse"].as_f64().is_some_and(|x| x <= 3e-5),
                                    "full logits outside calibrated tolerance at step {step}"
                                );
                            } else {
                                for field in ["edge_max_abs", "mean_delta", "rms_delta"] {
                                    ensure!(
                                        stats[field].as_f64().is_some_and(|x| x.abs() <= 1e-4),
                                        "{name} {field} exceeds 1e-4 at step {step}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
