//! FP32 NHWC vision primitives. Matrix projections share the Barbet GEMM backends.
use crate::ops::cpu::{for_rows, gemm};
use std::cell::RefCell;

#[derive(Clone, Copy, Debug)]
pub(crate) enum VisionOp {
    Patch(usize, usize, usize, usize),
    Depth(usize, usize, usize),
    Norm(usize, usize, bool),
    Bias(usize, usize, bool),
    Add(usize, usize),
    Rotate(usize),
    Attention(usize, usize, usize, usize, bool),
}

pub(super) fn gelu(x: f32) -> f32 {
    0.5 * x * (1. + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

pub(super) fn layer(
    dst: &mut [f32],
    src: &[f32],
    w: &[f32],
    bias: &[f32],
    eps: f32,
    activate: bool,
) {
    // Low-contrast CTC frames can have stddev near 0.005. Accumulate
    // moments in double precision so cancellation does not dominate logits.
    let mean = src.iter().map(|&x| f64::from(x)).sum::<f64>() / src.len() as f64;
    let var = src
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / src.len() as f64;
    let inv = (var + f64::from(eps)).sqrt().recip();
    for j in 0..src.len() {
        let v = (((f64::from(src[j]) - mean) * inv) * f64::from(w[j]) + f64::from(bias[j])) as f32;
        dst[j] = if activate { gelu(v) } else { v };
    }
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vvexpf(out: *mut f32, x: *const f32, n: *const i32);
}

fn exponentials(row: &mut [f32], max: f32, vector: bool) {
    #[cfg(target_os = "macos")]
    if vector && row.len() >= 64 {
        // Distinct input and output buffers. Bound stack use independently
        // of image resolution and keep the last partial block exact.
        let mut shifted = [0_f32; 1024];
        for block in row.chunks_mut(shifted.len()) {
            for (x, &v) in shifted.iter_mut().zip(block.iter()) {
                *x = v - max;
            }
            let n = block.len() as i32;
            // SAFETY: n is at most 1024. The two non-overlapping slices
            // are live for this synchronous call and have n initialized floats.
            unsafe { vvexpf(block.as_mut_ptr(), shifted.as_ptr(), &n) };
        }
        return;
    }
    #[cfg(not(target_os = "macos"))]
    let _ = vector;
    for v in row {
        *v = (*v - max).exp();
    }
}

fn softmax(scores: &mut [f32], gw: usize, vh: usize, vw: usize, vector: bool) {
    // Padding is rectangular. Exclude bottom rows altogether, and mask
    // only the padded right edge of each remaining row.
    let (row, bottom) = scores.split_at_mut(vh * gw);
    bottom.fill(0.);
    if vw < gw {
        for strip in row.chunks_exact_mut(gw) {
            strip[vw..].fill(f32::NEG_INFINITY);
        }
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    exponentials(row, max, vector);
    let den: f32 = row.iter().sum();
    for v in row {
        *v /= den;
    }
}

// Limit score scratch to 128 queries. All queries attend to valid keys only.
fn attention(
    out: &mut [f32],
    qkv: &[f32],
    n: usize,
    gw: usize,
    vh: usize,
    vw: usize,
    vector: bool,
) {
    let mut scores = vec![0.; 128 * n];
    for head in 0..12 {
        let src = &qkv[head * 64..];
        for start in (0..n).step_by(128) {
            let m = (n - start).min(128);
            let s = &mut scores[..m * n];
            gemm(
                s,
                &src[start * 2304..],
                &src[768..],
                [m, n, 64],
                [2304, 2304, n],
                true,
                0.125,
            );
            for_rows(s, n, |_, row| softmax(row, gw, vh, vw, vector));
            gemm(
                &mut out[start * 768 + head * 64..],
                s,
                &src[1536..],
                [m, 64, n],
                [n, 2304, 768],
                false,
                1.,
            );
        }
    }
}

impl VisionOp {
    pub(crate) fn cpu(self, out: &mut [f32], b: &[&RefCell<Vec<f32>>]) {
        let x = b[1].borrow();
        match self {
            Self::Patch(h, w, d, k) => {
                let side = (d * k * k).next_multiple_of(8);
                for i in 0..h * w / 4 {
                    let y = i / (w / 2) * 2;
                    let z = i % (w / 2) * 2;
                    for dy in 0..k {
                        for dx in 0..k {
                            let iy = (y + dy).wrapping_sub(k - 2);
                            let ix = (z + dx).wrapping_sub(k - 2);
                            if iy < h && ix < w {
                                let offset = i * side + (dy * k + dx) * d;
                                out[offset..offset + d]
                                    .copy_from_slice(&x[(iy * w + ix) * d..][..d]);
                            }
                        }
                    }
                }
            }
            Self::Depth(h, w, d) => {
                let weight = b[2].borrow();
                let bias = b[3].borrow();
                let (x, weight, bias) = (x.as_slice(), weight.as_slice(), bias.as_slice());
                for_rows(&mut out[..h * w * d], d, |i, dst| {
                    dst.copy_from_slice(bias);
                    for k in 0..49 {
                        let y = (i / w + k / 7).wrapping_sub(3);
                        let z = (i % w + k % 7).wrapping_sub(3);
                        if y < h && z < w {
                            let a = &x[(y * w + z) * d..][..d];
                            let w = &weight[k * d..][..d];
                            for j in 0..d {
                                dst[j] += a[j] * w[j];
                            }
                        }
                    }
                });
            }
            Self::Norm(n, d, act) => {
                let w = b[2].borrow();
                let bias = b[3].borrow();
                let (x, w, bias) = (x.as_slice(), w.as_slice(), bias.as_slice());
                for_rows(&mut out[..n * d], d, |i, dst| {
                    layer(dst, &x[i * d..(i + 1) * d], w, bias, 1e-6, act);
                });
            }
            Self::Bias(n, d, act) => {
                let bias = x.as_slice();
                for_rows(&mut out[..n * d], d, |_, row| {
                    for (v, t) in row.iter_mut().zip(bias) {
                        *v += t;
                    }
                    if act {
                        for v in row {
                            *v = gelu(*v);
                        }
                    }
                });
            }
            Self::Add(n, d) => {
                let bias = b[2].borrow();
                let gamma = b[3].borrow();
                for i in 0..n * d {
                    out[i] += (x[i] + bias[i % d]) * gamma[i % d];
                }
            }
            Self::Rotate(n) => {
                for i in 0..n * 24 {
                    for j in 0..32 {
                        let k = (i / 24) * 2304 + (i % 24) * 64 + 2 * j;
                        let t = (i / 24) * 64 + 2 * j;
                        let (u, v) = (out[k], out[k + 1]);
                        out[k] = u * x[t] - v * x[t + 1];
                        out[k + 1] = u * x[t + 1] + v * x[t];
                    }
                }
            }
            Self::Attention(n, gw, vh, vw, vector) => attention(out, &x, n, gw, vh, vw, vector),
        }
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn dispatch(self) -> (&'static str, [usize; 4], usize) {
        match self {
            Self::Patch(h, w, d, k) => (
                "ocr_patch",
                [h, w, d, k],
                h * w / 4 * (d * k * k).next_multiple_of(8),
            ),
            Self::Depth(h, w, d) => ("ocr_depth", [h, w, d, 0], h * w * d),
            Self::Norm(n, d, a) => ("ocr_norm", [n, d, a as usize, 0], n * 32),
            Self::Bias(n, d, a) => ("ocr_bias", [n, d, a as usize, 0], n * d),
            Self::Add(n, d) => ("ocr_add", [n, d, 0, 0], n * d),
            Self::Rotate(n) => ("ocr_rotate", [n, 0, 0, 0], n * 24 * 32),
            Self::Attention(n, gw, vh, vw, _) => ("ocr_attention", [n, gw, vh, vw], n * 12 * 32),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_masks_padding_and_handles_partial_vector_blocks() {
        for (h, w, vh, vw) in [
            (1, 1, 1, 1),
            (8, 8, 8, 8),
            (9, 11, 8, 9),
            (26, 74, 25, 73),
            (32, 32, 32, 31),
            (33, 64, 33, 64),
        ] {
            let scores = (0..h * w)
                .map(|i| {
                    if i / w >= vh || i % w >= vw {
                        10000.
                    } else {
                        (i % 43) as f32 * 0.5 - 20.
                    }
                })
                .collect::<Vec<_>>();
            let mut expected = scores.clone();
            for (i, v) in expected.iter_mut().enumerate() {
                if i / w >= vh || i % w >= vw {
                    *v = f32::NEG_INFINITY;
                }
            }
            let max = expected.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut den = 0.;
            for v in &mut expected {
                *v = (*v - max).exp();
                den += *v;
            }
            for v in &mut expected {
                *v /= den;
            }
            for vector in [false, true] {
                let mut actual = scores.clone();
                softmax(&mut actual, w, vh, vw, vector);
                for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    if !vector || i / w >= vh || i % w >= vw {
                        assert_eq!(a.to_bits(), b.to_bits());
                    } else {
                        assert!((a - b).abs() < 1e-6);
                    }
                }
            }
        }
    }
}
