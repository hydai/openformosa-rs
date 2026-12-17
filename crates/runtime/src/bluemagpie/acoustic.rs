//! V1 inference with the reference text-only prefix, optional centroid,
//! per-step speaker gates, finite scalar quantization and CFG-Zero* Euler.
use super::{mini::Stack, weights::Table};
use crate::{
    Timing,
    ops::{Engine, cpu::gemm},
};
use anyhow::{Result, ensure};
use std::time::Instant;

const EST: &str = "feat_decoder.estimator";
pub(super) fn linear(w: &Table, name: &str, x: &[f32], d: usize) -> Vec<f32> {
    let weight = &w[&format!("{name}.weight")];
    let (length, width) = (x.len() / d, weight.len() / d);
    let mut y = vec![0.; length * width];
    gemm(
        &mut y,
        x,
        weight,
        [length, width, d],
        [d, d, width],
        true,
        1.,
    );
    if let Some(b) = w.get(&format!("{name}.bias")) {
        for row in y.chunks_exact_mut(width) {
            for (v, t) in row.iter_mut().zip(b) {
                *v += t;
            }
        }
    }
    y
}

fn norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    for row in y.chunks_exact_mut(weight.len()) {
        let inv = (row.iter().map(|v| v * v).sum::<f32>() / weight.len() as f32 + 1e-6)
            .sqrt()
            .recip();
        for (v, w) in row.iter_mut().zip(weight) {
            *v = *v * inv * w;
        }
    }
    y
}
fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1. + (-*v).exp();
    }
}
fn increase(x: &mut [f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

pub(super) fn adapt(w: &Table, seq: &[f32]) -> Vec<f32> {
    let mut y = linear(
        w,
        "tslm_adapter.proj",
        &norm(seq, &w["tslm_adapter.norm.weight"]),
        1536,
    );
    let h = norm(&y, &w["tslm_adapter.blocks.0.norm.weight"]);
    let mut gate = linear(w, "tslm_adapter.blocks.0.gate_proj", &h, 2048);
    silu(&mut gate);
    for (v, t) in gate
        .iter_mut()
        .zip(linear(w, "tslm_adapter.blocks.0.up_proj", &h, 2048))
    {
        *v *= t;
    }
    increase(
        &mut y,
        &linear(w, "tslm_adapter.blocks.0.down_proj", &gate, 4096),
    );
    y
}

pub(super) fn quantize(w: &Table, x: &[f32]) -> Vec<f32> {
    let mut q = linear(w, "fsq_layer.in_proj", x, 2048);
    for v in &mut q {
        *v = (v.tanh() * 9.).round_ties_even() / 9.;
    }
    linear(w, "fsq_layer.out_proj", &q, 512)
}

pub(super) struct Voice {
    pub slot: Option<Vec<f32>>,
    vox: Vec<f32>,
    dit: Vec<f32>,
}
impl Voice {
    pub fn new(w: &Table, voice: Option<&[f32; 192]>) -> Self {
        let bias = |name: &str| {
            let Some(v) = voice else {
                return vec![0.; 2048];
            };
            let gate = w[&format!("spk_{name}_gate")][0].tanh();
            let mut y = linear(w, &format!("spk_to_{name}"), v, 192);
            for x in &mut y {
                *x *= gate;
            }
            y
        };
        let slot = voice.map(|v| {
            linear(
                w,
                "speaker_projector.proj",
                &norm(v, &w["speaker_projector.norm.weight"]),
                192,
            )
        });
        Self {
            slot,
            vox: bias("vox"),
            dit: bias("dit"),
        }
    }
    pub fn apply(&self, x: &mut [f32]) {
        increase(x, &self.vox);
    }
    pub fn condition(&self, w: &Table, h: &[f32], r: &[f32]) -> Vec<f32> {
        // The pinned V1 release has no spk_res_gate. Upstream initializes
        // that optional branch to zero. The other two biases are learned.
        let mut mu = linear(w, "lm_to_dit_proj", h, 2048);
        mu.extend(linear(w, "res_to_dit_proj", r, 2048));
        increase(&mut mu, &self.dit);
        mu
    }
}

pub(super) fn stop(w: &Table, h: &[f32], r: &[f32]) -> f32 {
    let mut x = linear(w, "stop_context_proj", r, 2048);
    let gate = w["stop_context_gate"][0].tanh();
    for (t, v) in x.iter_mut().zip(h) {
        *t = *t * gate + v;
    }
    let mut y = linear(w, "stop_proj", &x, 2048);
    silu(&mut y);
    let p = linear(w, "stop_head", &y, 2048);
    (1. + (p[0] - p[1]).exp()).recip()
}

fn time_embedding(w: &Table, name: &str, t: f32) -> Vec<f32> {
    let mut x = vec![0.; 1024];
    let c = 10000f32.ln() / 511.;
    for i in 0..512 {
        let angle = 1000. * t * (-(i as f32) * c).exp();
        (x[i], x[i + 512]) = angle.sin_cos();
    }
    let mut y = linear(w, &format!("{EST}.{name}.linear_1"), &x, 1024);
    silu(&mut y);
    linear(w, &format!("{EST}.{name}.linear_2"), &y, 1024)
}
pub(super) struct Schedule(Vec<(f32, Vec<f32>)>);

impl Schedule {
    pub fn new(w: &Table, n: usize) -> Self {
        let step = 1. / n as f32;
        let span: Vec<_> = (0..=n)
            .map(|i| {
                let t = if i < n.div_ceil(2) {
                    1. - i as f32 * step
                } else {
                    (n - i) as f32 * step
                };
                t + ((std::f32::consts::FRAC_PI_2 * t).cos() - 1. + t)
            })
            .collect();
        let delta = time_embedding(w, "delta_time_mlp", 0.);
        let mut t = span[0];
        let mut entries = vec![];
        let skip = 1.max((n + 1) / 25);
        for (j, &next) in span[1..].iter().enumerate() {
            let dt = t - next;
            if j >= skip {
                let mut emb = time_embedding(w, "time_mlp", t);
                increase(&mut emb, &delta);
                entries.push((dt, emb));
            }
            t -= dt;
        }
        Self(entries)
    }

    pub fn sample<E: Engine>(
        &self,
        stack: &mut Stack<'_, E>,
        w: &Table,
        mu: &[f32],
        previous: &[f32],
        mut x: Vec<f32>,
        cfg: f32,
    ) -> Result<Patch> {
        let start = Instant::now();
        let cond = linear(w, "feat_decoder.estimator.cond_proj", previous, 64);
        let mut timing = Timing::default();
        #[cfg(test)]
        let mut velocity = Vec::new();
        for (dt, emb) in &self.0 {
            let projected = linear(w, "feat_decoder.estimator.in_proj", &x, 64);
            let mut seq = Vec::with_capacity(22 * 1024);
            seq.extend_from_slice(mu);
            seq.extend_from_slice(emb);
            seq.extend_from_slice(&cond);
            seq.extend_from_slice(&projected);
            seq.resize(13 * 1024, 0.);
            seq.extend_from_within(2 * 1024..11 * 1024);
            let (hidden, t) = stack.forward(&seq)?;
            super::add_time(&mut timing, t);
            let mut rows = hidden[7 * 1024..11 * 1024].to_vec();
            rows.extend_from_slice(&hidden[18 * 1024..]);
            let y = linear(w, "feat_decoder.estimator.out_proj", &rows, 1024);
            #[cfg(test)]
            if velocity.is_empty() {
                velocity = y.clone();
            }
            let (pos, neg) = y.split_at(256);
            let dot = pos.iter().zip(neg).map(|(p, n)| p * n).sum::<f32>();
            let scale = dot / (neg.iter().map(|n| n * n).sum::<f32>() + 1e-8);
            for ((v, p), m) in x.iter_mut().zip(pos).zip(neg) {
                let u = m * scale;
                *v -= dt * (u + cfg * (p - u));
            }
        }
        ensure!(x.iter().all(|v| v.is_finite()), "nonfinite flow output");
        Ok(Patch {
            x,
            timing,
            wall_ms: super::elapsed(start),
            #[cfg(test)]
            velocity,
        })
    }
}
pub(super) struct Patch {
    pub x: Vec<f32>,
    pub timing: Timing,
    pub wall_ms: f64,
    #[cfg(test)]
    pub velocity: Vec<f32>,
}

pub(super) fn encode<E: Engine>(
    w: &Table,
    stack: &mut Stack<'_, E>,
    x: &[f32],
) -> Result<(Vec<f32>, Timing)> {
    let mut input = w["feat_encoder.special_token"].clone();
    input.extend(linear(w, "feat_encoder.in_proj", x, 64));
    let (mut y, timing) = stack.forward(&input)?;
    y.truncate(1024);
    Ok((y, timing))
}
pub(super) fn residual_prompt(w: &Table, x: &[f32], centroid: bool) -> Vec<f32> {
    let mut input = Vec::with_capacity(2 * x.len());
    for row in x.as_chunks::<2048>().0 {
        input.extend_from_slice(row);
        input.resize(input.len() + 2048, 0.);
    }
    // Upstream _build_inputs gives an explicit centroid neither a text
    // nor a feature mask. Only the learned null slot is a text position.
    if centroid {
        input[..2048].fill(0.);
    }
    linear(w, "fusion_concat_proj", &input, 4096)
}
pub(super) fn residual_step(w: &Table, h: &[f32], local: &[f32]) -> Vec<f32> {
    let mut input = h.to_vec();
    input.extend(linear(w, "enc_to_lm_proj", local, 1024));
    linear(w, "fusion_concat_proj", &input, 4096)
}
