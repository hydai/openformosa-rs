//! The four small, bidirectional prompt layers run once per session on the CPU.
//! The bridge takes only the new 12.5 Hz rows on a streaming step.
use crate::{Artifact, HIDDEN, ops::cpu::gemm};
use anyhow::{Result, ensure};
use std::collections::HashMap;

pub(super) type Tables = HashMap<String, Vec<f32>>;

fn affine(x: &[f32], weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let n = bias.len();
    let k = weight.len() / n;
    let m = x.len() / k;
    let mut y = vec![0.; m * n];
    gemm(&mut y, x, weight, [m, n, k], [k, k, n], true, 1.);
    for row in y.chunks_exact_mut(n) {
        for (a, b) in row.iter_mut().zip(bias) {
            *a += b;
        }
    }
    y
}
fn linear(w: &Tables, base: &str, x: &[f32]) -> Vec<f32> {
    affine(
        x,
        &w[&format!("{base}.weight")],
        &w[&format!("{base}.bias")],
    )
}

fn norm(w: &Tables, base: &str, x: &[f32]) -> Vec<f32> {
    let weight = &w[&format!("{base}.weight")];
    let bias = &w[&format!("{base}.bias")];
    let mut y = x.to_vec();
    for row in y.chunks_exact_mut(weight.len()) {
        let mean = row.iter().sum::<f32>() / row.len() as f32;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / row.len() as f32;
        let inv = (var + 1e-5).sqrt().recip();
        for (j, v) in row.iter_mut().enumerate() {
            *v = (*v - mean) * inv * weight[j] + bias[j];
        }
    }
    y
}
fn gelu(x: &mut [f32]) {
    for v in x {
        *v *= 0.5 * (1. + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
    }
}

fn attention(qkv: &[f32], n: usize) -> Vec<f32> {
    let mut output = vec![0.; n * 384];
    let mut scores = vec![0.; n * n];
    for head in 0..6 {
        let q = &qkv[head * 64..];
        let k = &q[384..];
        let v = &k[384..];
        gemm(&mut scores, q, k, [n, n, 64], [1152, 1152, n], true, 0.125);
        for row in scores.chunks_exact_mut(n) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for p in row.iter_mut() {
                *p = (*p - max).exp();
                sum += *p;
            }
            for p in row {
                *p /= sum;
            }
        }
        gemm(
            &mut output[head * 64..],
            &scores,
            v,
            [n, 64, n],
            [n, 1152, 384],
            false,
            1.,
        );
    }
    output
}
pub(super) fn condition(w: &Tables, lm: &Artifact, controls: &str) -> Result<Vec<f32>> {
    let ids = lm.encode(controls)?;
    ensure!(
        (1..=512).contains(&ids.len()),
        "invalid acoustic prompt length"
    );
    let mut x = linear(w, "conditioner.project", &lm.embeddings(&ids)?);
    for i in 0..4 {
        let name = |key: &str| format!("conditioner.transformer.layers.{i}.{key}");
        let a = norm(w, &name("norm1"), &x);
        let qkv = affine(
            &a,
            &w[&name("self_attn.in_proj_weight")],
            &w[&name("self_attn.in_proj_bias")],
        );
        let v = attention(&qkv, ids.len());
        let branch = linear(w, &name("self_attn.out_proj"), &v);
        for (v, b) in x.iter_mut().zip(branch) {
            *v += b
        }
        let mut b = linear(w, &name("linear1"), &norm(w, &name("norm2"), &x));
        gelu(&mut b);
        let ff = linear(w, &name("linear2"), &b);
        for (v, b) in x.iter_mut().zip(ff) {
            *v += b
        }
    }
    ensure!(x.iter().all(|v| v.is_finite()), "nonfinite acoustic prompt");
    Ok(x)
}

pub(super) fn bridge(w: &Tables, h12: &[f32]) -> Result<Vec<f32>> {
    if h12.is_empty() {
        return Ok(Vec::new());
    }
    let mut x = linear(w, "bridge.layers.1", &norm(w, "bridge.layers.0", h12));
    gelu(&mut x);
    let mut y = linear(w, "bridge.layers.3", &x);
    let scale = w["bridge.scale"][0];
    for v in &mut y {
        *v *= scale;
    }
    ensure!(
        y.len() == h12.len() / 640 * HIDDEN && y.iter().all(|v| v.is_finite()),
        "invalid audio embeddings"
    );
    Ok(y)
}
