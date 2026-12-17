//! Causal 48 kHz AudioVAE decoder. Convolutions use time-major frames
//! and the same Accelerate SGEMM as the CPU transformer.
use super::weights::Table;
use crate::ops::cpu::gemm;
use anyhow::{Result, ensure};
pub(super) struct Decoder(Table);

fn snake(x: &mut [f32], a: &[f32]) {
    for row in x.chunks_exact_mut(a.len()) {
        for (v, &scale) in row.iter_mut().zip(a) {
            let s = (scale * *v).sin();
            *v += (scale + 1e-9).recip() * (s * s);
        }
    }
}
fn bias(x: &mut [f32], b: &[f32]) {
    for row in x.chunks_exact_mut(b.len()) {
        for (v, k) in row.iter_mut().zip(b) {
            *v += k;
        }
    }
}
fn depth(x: &[f32], w: &[f32], b: &[f32], dilation: usize) -> Vec<f32> {
    let d = b.len();
    let mut y = vec![0.; x.len()];
    for (i, dst) in y.chunks_exact_mut(d).enumerate() {
        dst.copy_from_slice(b);
        for k in 0..7 {
            if let Some(j) = i.checked_sub((6 - k) * dilation) {
                for ((v, u), weight) in dst.iter_mut().zip(&x[j * d..]).zip(w.as_chunks::<7>().0) {
                    *v += u * weight[k];
                }
            }
        }
    }
    y
}
fn point(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let (d, out) = (w.len() / b.len(), b.len());
    let len = x.len() / d;
    let mut y = vec![0.; len * out];
    gemm(&mut y, x, w, [len, out, d], [d, d, out], true, 1.);
    bias(&mut y, b);
    y
}

// Kernel width is twice the stride. Fold two adjacent projection rows
// into each output group and drop the trailing stride, including stride 5.
fn transpose(x: &[f32], w: &[f32], b: &[f32], stride: usize) -> Vec<f32> {
    let out = b.len();
    let d = out * 2;
    let n = x.len() / d;
    let m = out * stride;
    let mut y = vec![0.; n * m];
    let mut block = vec![0.; 256 * m * 2];
    for i in (0..n).step_by(256) {
        let rows = 256.min(n - i);
        gemm(
            &mut block,
            &x[i * d..],
            w,
            [rows, 2 * m, d],
            [d, 2 * m, 2 * m],
            false,
            1.,
        );
        for j in 0..rows {
            let dst = &mut y[(i + j) * m..];
            for c in 0..out {
                let taps = &block[j * 2 * m + c * 2 * stride..];
                for t in 0..(2 * stride).min(dst.len() / out) {
                    dst[t * out + c] += taps[t];
                }
            }
        }
    }
    bias(&mut y, b);
    y
}

impl Decoder {
    pub fn new(mut w: Table) -> Result<Self> {
        let keys: Vec<_> = w
            .keys()
            .filter_map(|k| k.strip_suffix(".weight_g").map(str::to_owned))
            .collect();
        ensure!(keys.len() == 45, "unexpected AudioVAE convolutions");
        for key in keys {
            let g = w.remove(&format!("{key}.weight_g")).unwrap();
            let mut v = w.remove(&format!("{key}.weight_v")).unwrap();
            let width = v.len() / g.len();
            for (row, mag) in v.chunks_exact_mut(width).zip(g) {
                let norm = row
                    .iter()
                    .map(|&n| f64::from(n).powi(2))
                    .sum::<f64>()
                    .sqrt() as f32;
                ensure!(norm > 0. && norm.is_finite(), "invalid AudioVAE kernel");
                for a in row {
                    *a *= mag / norm;
                }
            }
            w.insert(key, v);
        }
        Ok(Self(w))
    }
    pub fn decode(&self, latent: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            !latent.is_empty() && latent.len().is_multiple_of(256),
            "expected complete latent patches"
        );
        let w = &self.0;
        let mut x = depth(latent, &w["model.0"], &w["model.0.bias"], 1);
        x = point(&x, &w["model.1"], &w["model.1.bias"]);
        for (i, stride) in [8, 6, 5, 2, 2, 2].into_iter().enumerate() {
            let l = i + 2;
            let prefix = format!("model.{l}.block");
            let get = |s: &str| &w[&format!("{prefix}.{s}")];
            let d = get("0.alpha").len();
            let cond = |s: &str| &w[&format!("sr_cond_model.{l}.{s}_embed.weight")][3 * d..];
            let (scale, offset) = (cond("scale"), cond("bias"));
            for row in x.chunks_exact_mut(d) {
                for ((v, s), b) in row.iter_mut().zip(scale).zip(offset) {
                    *v = *v * s + b;
                }
            }
            snake(&mut x, get("0.alpha"));
            x = transpose(&x, get("1"), get("1.bias"), stride);
            for (u, dilation) in [1, 3, 9].into_iter().enumerate() {
                let p = format!("{}.block", u + 2);
                let param = |s: &str| get(&format!("{p}.{s}"));
                let mut y = x.clone();
                snake(&mut y, param("0.alpha"));
                y = depth(&y, param("1"), param("1.bias"), dilation);
                snake(&mut y, param("2.alpha"));
                let z = point(&y, param("3"), param("3.bias"));
                for (v, r) in x.iter_mut().zip(z) {
                    *v += r;
                }
            }
        }
        snake(&mut x, &w["model.8.alpha"]);
        let final_w = &w["model.9"];
        let b = w["model.9.bias"][0];
        let mut out = Vec::with_capacity(x.len() / 32);
        for i in 0..x.len() / 32 {
            let mut y = b;
            for tap in 0..7 {
                if let Some(j) = i.checked_sub(6 - tap) {
                    for (a, f) in x[j * 32..].iter().zip(final_w.as_chunks::<7>().0) {
                        y += a * f[tap];
                    }
                }
            }
            out.push(y.tanh());
        }
        ensure!(
            out.len() == latent.len() / 256 * 7680 && out.iter().all(|v| v.is_finite()),
            "invalid waveform"
        );
        Ok(out)
    }
}

#[test]
fn transpose_overlaps_then_trims() {
    let y = transpose(
        &[1., 0., 2., 0.],
        &[1., 2., 3., 4., 0., 0., 0., 0.],
        &[1.],
        2,
    );
    assert_eq!(y, [2., 3., 6., 9.]);
}
