use super::{
    image::Prepared,
    ops::{gelu, layer},
    weights::Tables,
};
use crate::ops::cpu::gemm;
use anyhow::{Result, ensure};

pub(super) struct Reading {
    pub text: String,
    pub conf: Vec<f32>,
    pub frames: usize,
    #[cfg(test)]
    pub ids: Vec<u32>,
    #[cfg(test)]
    pub logp: Vec<f32>,
}

fn collapse(seq: impl Iterator<Item = (usize, f32)>, alphabet: &[char]) -> (String, Vec<f32>) {
    let mut text = String::new();
    let mut confidence = Vec::<f32>::new();
    let mut prev = 0;
    for (id, p) in seq {
        if id != 0 {
            if id != prev {
                text.push(alphabet[id - 1]);
                confidence.push(p);
            } else if let Some(c) = confidence.last_mut() {
                *c = (*c).max(p);
            }
        }
        prev = id;
    }
    (text, confidence)
}

pub(super) fn read(
    w: &Tables,
    alphabet: &[char],
    grid: &[f32],
    img: &Prepared,
    vertical: bool,
) -> Result<Reading> {
    let [h, width] = img.size.fitted.map(|s| s.div_ceil(16));
    let cols = img.size.grid[1];
    let (long, short) = if vertical { (h, width) } else { (width, h) };
    let mut pool = vec![0.; long * 768];
    for i in 0..long {
        let row = &mut pool[i * 768..][..768];
        for j in 0..short {
            let k = if vertical { i * cols + j } else { j * cols + i };
            for (dst, v) in row.iter_mut().zip(&grid[k * 768..]) {
                *dst += v;
            }
        }
        for x in row {
            *x /= short as f32;
        }
    }
    let frames = 2 * long;
    let mut up = vec![0.; frames * 512];
    gemm(
        &mut up,
        &pool,
        &w["up.weight"],
        [long, 1024, 768],
        [768, 768, 1024],
        true,
        1.,
    );
    let mut norm = vec![0.; up.len()];
    for (i, row) in up.as_chunks_mut::<512>().0.iter_mut().enumerate() {
        for (v, b) in row.iter_mut().zip(&w["up.bias"][i % 2 * 512..]) {
            *v = gelu(*v + b);
        }
        layer(
            &mut norm[i * 512..][..512],
            row,
            &w["norm.weight"],
            &w["norm.bias"],
            1e-5,
            false,
        );
    }
    let classes = alphabet.len() + 1;
    let mut logits = vec![0.; frames * classes];
    gemm(
        &mut logits,
        &norm,
        &w["out.weight"],
        [frames, classes, 512],
        [512, 512, classes],
        true,
        1.,
    );
    let mut ids = Vec::with_capacity(frames);
    let mut probs = Vec::with_capacity(frames);
    for row in logits.chunks_exact_mut(classes) {
        let mut best = 0;
        for i in 0..classes {
            row[i] += w["out.bias"][i];
            if row[i] > row[best] {
                best = i;
            }
        }
        let peak = row[best];
        let logz = row
            .iter()
            .map(|x| f64::from((x - peak).exp()))
            .sum::<f64>()
            .ln() as f32;
        ensure!(logz.is_finite(), "nonfinite CTC scores");
        ids.push(best as u32);
        probs.push((-logz).exp());
        #[cfg(test)]
        for x in row {
            *x = (*x - peak) - logz;
        }
    }
    let (text, conf) = collapse(ids.iter().map(|&id| id as usize).zip(probs), alphabet);
    Ok(Reading {
        text,
        conf,
        frames,
        #[cfg(test)]
        ids,
        #[cfg(test)]
        logp: logits,
    })
}

#[test]
fn blank_separates_repeats() {
    let (s, p) = collapse(
        [(1, 0.3), (1, 0.8), (0, 0.9), (1, 0.7), (2, 0.6)].into_iter(),
        &['甲', '乙'],
    );
    assert_eq!(s, "甲甲乙");
    assert_eq!(p, [0.8, 0.7, 0.6]);
}
