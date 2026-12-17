//! Pinned V2 English letter-to-phone network. Batch only the live beams.
//! Encoder memory and decoder cross-attention projections are shared by all hypotheses.
use super::{Table, elapsed, host_norm, project, read_weights};
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::Value;
use std::{collections::VecDeque, path::Path, time::Instant};

const D: usize = 256;
const WIDTH: usize = 64;
const VOCAB: usize = 57;
const BEAM: usize = 8;
const N_BEST: usize = 4;
const CACHE: usize = 256;
const LAYERS: usize = 4;
type Weights = Table<Vec<f32>>;
type Candidates = Vec<(Vec<u8>, f64)>;

#[derive(Clone, Serialize)]
pub(super) struct Prediction {
    pub(super) candidates: Candidates,
    steps: usize,
    cached: bool,
    model_ms: f64,
}

pub(super) struct G2p {
    weights: Weights,
    cache: VecDeque<(String, Prediction)>,
}

#[derive(Clone)]
struct Beam {
    ids: Vec<u8>,
    score: f64,
    // Each sequence contains K followed by V for each generated position.
    history: [Vec<f32>; LAYERS],
}

fn embedding(weights: &Weights, name: &str, id: u8, pos: usize, out: &mut Vec<f32>) {
    let start = id as usize * D;
    out.extend(
        weights[name][start..start + D]
            .iter()
            .zip(&weights["pos.weight"][pos * D..])
            .map(|(x, p)| x * 16.0 + p),
    );
}

fn norm(weights: &Weights, prefix: &str, x: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    host_norm(weights, prefix, &mut out);
    out
}

fn add(residual: &mut [f32], values: &[f32]) {
    for (v, x) in residual.iter_mut().zip(values) {
        *v += x;
    }
}

fn ff(weights: &Weights, layer: &str, x: &mut [f32], index: usize) {
    let input = norm(weights, &format!("{layer}.norm{index}"), x);
    let mut hidden = project(weights, &format!("{layer}.linear1"), &input, D);
    hidden.iter_mut().for_each(|h| *h = h.max(0.));
    add(
        x,
        &project(weights, &format!("{layer}.linear2"), &hidden, 4 * D),
    );
}

// Each query attends to encoder rows or to just its own beam prefix.
// Encoder QKV has stride 3D. Cross-attention and cached self-attention have stride 2D.
fn attend(q: &[f32], kv: &[f32], stride: usize, mask: &[u8], out: &mut [f32]) {
    let mut scores = [0f32; 48];
    let count = kv.len().div_ceil(stride);
    for offset in (0..D).step_by(WIDTH) {
        let mut peak = f32::NEG_INFINITY;
        for (i, row) in kv.chunks(stride).enumerate() {
            let a = &q[offset..offset + WIDTH];
            let b = &row[offset..offset + WIDTH];
            let s = if mask.get(i) == Some(&0) {
                f32::NEG_INFINITY
            } else {
                a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() * 0.125
            };
            peak = peak.max(s);
            scores[i] = s;
        }
        let mut sum = 0.;
        for s in &mut scores[..count] {
            *s = (*s - peak).exp();
            sum += *s;
        }
        let dest = &mut out[offset..offset + WIDTH];
        dest.fill(0.);
        for (s, row) in scores.iter().zip(kv.chunks(stride)) {
            let p = *s / sum;
            for (d, v) in dest.iter_mut().zip(&row[D + offset..]) {
                *d += p * v;
            }
        }
    }
}

fn encode(w: &Weights, word: &str) -> Vec<Vec<f32>> {
    let mut x = Vec::with_capacity(word.len() * D);
    for (pos, c) in word.bytes().enumerate() {
        embedding(
            w,
            "ce.weight",
            if c == b'\'' { 27 } else { c - b'a' + 1 },
            pos,
            &mut x,
        );
    }
    let mut context = vec![0.; x.len()];
    for i in 0..LAYERS {
        let layer = format!("tf.encoder.layers.{i}");
        let input = norm(w, &format!("{layer}.norm1"), &x);
        let qkv = project(w, &format!("{layer}.self_attn.qkv"), &input, D);
        for (q, out) in qkv
            .as_chunks::<{ 3 * D }>()
            .0
            .iter()
            .zip(context.as_chunks_mut::<D>().0.iter_mut())
        {
            attend(q, &qkv[D..], 3 * D, &[], out);
        }
        add(
            &mut x,
            &project(w, &format!("{layer}.self_attn.out_proj"), &context, D),
        );
        ff(w, &layer, &mut x, 2);
    }
    host_norm(w, "tf.encoder.norm", &mut x);
    (0..LAYERS)
        .map(|i| {
            project(
                w,
                &format!("tf.decoder.layers.{i}.multihead_attn.kv"),
                &x,
                D,
            )
        })
        .collect()
}

fn decode(w: &Weights, memory: &[Vec<f32>], beams: &mut [Beam]) -> Vec<f32> {
    let mut x = Vec::with_capacity(beams.len() * D);
    for beam in beams.iter() {
        let pos = beam.ids.len() - 1;
        embedding(w, "pe.weight", beam.ids[pos], pos, &mut x);
    }
    let mut context = vec![0.; x.len()];
    for (i, kv) in memory.iter().enumerate() {
        let layer = format!("tf.decoder.layers.{i}");
        let input = norm(w, &format!("{layer}.norm1"), &x);
        let qkv = project(w, &format!("{layer}.self_attn.qkv"), &input, D);
        for ((row, beam), out) in qkv
            .as_chunks::<{ 3 * D }>()
            .0
            .iter()
            .zip(beams.iter_mut())
            .zip(context.as_chunks_mut::<D>().0.iter_mut())
        {
            beam.history[i].extend_from_slice(&row[D..]);
            attend(row, &beam.history[i], 2 * D, &beam.ids, out);
        }
        add(
            &mut x,
            &project(w, &format!("{layer}.self_attn.out_proj"), &context, D),
        );
        let input = norm(w, &format!("{layer}.norm2"), &x);
        let query = project(w, &format!("{layer}.multihead_attn.q"), &input, D);
        for (q, out) in query
            .as_chunks::<D>()
            .0
            .iter()
            .zip(context.as_chunks_mut::<D>().0.iter_mut())
        {
            attend(q, kv, 2 * D, &[], out);
        }
        add(
            &mut x,
            &project(w, &format!("{layer}.multihead_attn.out_proj"), &context, D),
        );
        ff(w, &layer, &mut x, 3);
    }
    host_norm(w, "tf.decoder.norm", &mut x);
    project(w, "out", &x, D)
}

fn search(weights: &Weights, word: &str) -> Result<Prediction> {
    let start = Instant::now();
    let memory = encode(weights, word);
    let mut live = vec![Beam {
        ids: vec![1],
        score: 0.,
        history: Default::default(),
    }];
    let mut done = Candidates::new();
    let mut steps = 0;
    for _ in 0..48.min(3 * word.len() + 4) {
        steps += 1;
        let scores = decode(weights, &memory, &mut live);
        ensure!(scores.iter().all(|s| s.is_finite()), "invalid G2P scores");
        let mut ranked = Vec::with_capacity(BEAM * VOCAB);
        for (i, row) in scores.as_chunks::<VOCAB>().0.iter().enumerate() {
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum = row.iter().map(|s| (*s - peak).exp()).sum::<f32>().ln();
            for (token, s) in row.iter().enumerate() {
                ranked.push((
                    live[i].score + f64::from(*s - peak - log_sum),
                    i,
                    token as u8,
                ));
            }
        }
        // No beam can contribute more than eight tokens to the global top eight.
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut next = Vec::new();
        for &(score, parent, t) in &ranked[..BEAM] {
            if t == 2 {
                done.push((live[parent].ids[1..].to_vec(), score));
            } else {
                let mut beam = live[parent].clone();
                beam.ids.push(t);
                beam.score = score;
                next.push(beam);
            }
        }
        done.sort_by(|a, b| b.1.total_cmp(&a.1));
        if next.is_empty() || (done.len() >= BEAM && next[0].score < done[N_BEST - 1].1) {
            break;
        }
        live = next;
    }
    let mut candidates = Candidates::new();
    for (phones, score) in done {
        if !phones.is_empty()
            && phones.iter().all(|&t| t > 2)
            && !candidates.iter().any(|(p, _)| *p == phones)
        {
            candidates.push((phones, score));
            if candidates.len() == N_BEST {
                break;
            }
        }
    }
    Ok(Prediction {
        candidates,
        steps,
        cached: false,
        model_ms: elapsed(start),
    })
}

impl G2p {
    pub(super) fn load(dir: &Path, spec: &Value) -> Result<Self> {
        let mut weights = Table::new();
        read_weights(dir, "g2p.safetensors", spec, |name, data| {
            ensure!(data.iter().all(|x| x.is_finite()), "nonfinite G2P tensor");
            weights.insert(name.to_string(), data);
            Ok(())
        })?;
        ensure!(
            weights.len() == 137 && weights.values().map(Vec::len).sum::<usize>() == 7_426_617,
            "invalid G2P checkpoint"
        );
        Ok(Self {
            weights,
            cache: VecDeque::new(),
        })
    }
    pub(super) fn predict(&mut self, word: &str) -> Result<Prediction> {
        ensure!(
            (1..=40).contains(&word.len())
                && word.bytes().all(|b| b.is_ascii_lowercase() || b == b'\''),
            "invalid G2P key"
        );
        if let Some((_, cached)) = self.cache.iter().find(|(s, _)| s == word) {
            return Ok(Prediction {
                cached: true,
                model_ms: 0.,
                steps: 0,
                candidates: cached.candidates.clone(),
            });
        }
        let result = search(&self.weights, word)?;
        if self.cache.len() == CACHE {
            self.cache.pop_front();
        }
        self.cache.push_back((word.into(), result.clone()));
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_masks_and_head_strides() {
        for stride in [2 * D, 3 * D] {
            let mut kv = vec![0.; stride + 2 * D];
            let q = vec![1.; D];
            for head in 0..4 {
                kv[D + head * WIDTH..D + (head + 1) * WIDTH].fill(head as f32);
                kv[stride + D + head * WIDTH..stride + D + (head + 1) * WIDTH]
                    .fill(head as f32 + 2.);
            }
            let mut out = vec![0.; D];
            attend(&q, &kv, stride, &[], &mut out);
            for (i, v) in out.iter().enumerate() {
                assert_eq!(*v, (i / WIDTH) as f32 + 1.);
            }
            attend(&q, &kv, stride, &[1, 0], &mut out);
            for (i, v) in out.iter().enumerate() {
                assert_eq!(*v, (i / WIDTH) as f32);
            }
        }
    }
}
