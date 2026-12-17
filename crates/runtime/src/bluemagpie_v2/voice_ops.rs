//! Batch-one FP32 speaker flow. The output of each step is the next step's input.
use super::ops::D;
use crate::ops::cpu::gemm;
use std::cell::RefCell;

pub(super) const WIDTH: usize = 192;
pub(super) const STEPS: usize = 32;
pub(super) const BLOCKS: usize = 8;

#[derive(Clone, Copy, Debug)]
pub(crate) enum VoiceOp {
    Input(usize),
    Norm(Option<usize>),
    Up,
    Down,
    Euler(usize),
}
impl VoiceOp {
    #[cfg(target_os = "macos")]
    pub(crate) fn dispatch(self) -> (&'static str, [usize; 4], usize) {
        match self {
            Self::Norm(slot) => (
                "v2_voice_norm",
                [slot.unwrap_or(BLOCKS * STEPS), 0, 0, 0],
                32,
            ),
            Self::Input(step) => ("v2_voice_linear", [WIDTH, 0, step, 0], D * 32),
            Self::Up => ("v2_voice_linear", [D, 1, 0, 0], 2 * D * 32),
            Self::Down => ("v2_voice_linear", [2 * D, 2, 0, 0], D * 32),
            Self::Euler(step) => ("v2_voice_linear", [D, 3, step, 0], WIDTH * 32),
        }
    }
    pub(crate) fn cpu(self, y: &mut [f32], x: &[f32], b: &[&RefCell<Vec<f32>>]) {
        let (w, bias) = (&b[2].borrow(), &b[3].borrow());
        if let Self::Norm(slot) = self {
            let (mean, scale) = moments(x);
            let schedule = b[4].borrow();
            for j in 0..D {
                let n = (x[j] - mean) * scale * w[j] + bias[j];
                y[j] = if let Some(slot) = slot {
                    let offset = slot * 2 * D + j;
                    n * (1. + schedule[offset]) + schedule[offset + D]
                } else {
                    n
                };
            }
            return;
        }
        let input = match self {
            Self::Input(step) => &x[step * WIDTH..(step + 1) * WIDTH],
            _ => x,
        };
        let (k, n) = (input.len(), bias.len());
        let mut residual = [0f32; D];
        let dst = match self {
            Self::Down => &mut residual[..],
            Self::Euler(step) => &mut y[(STEPS + 1 + step) * WIDTH..][..WIDTH],
            _ => &mut *y,
        };
        gemm(dst, input, w, [1, n, k], [k, k, n], true, 1.);
        for (v, b) in dst.iter_mut().zip(bias.iter()) {
            *v += b;
            if matches!(self, Self::Up) {
                *v /= 1. + exp(-*v);
            }
        }
        match self {
            Self::Down => {
                for (a, b) in y.iter_mut().zip(residual) {
                    *a += b;
                }
            }
            Self::Euler(step) => {
                for j in 0..WIDTH {
                    let i = step * WIDTH + j;
                    y[i + WIDTH] = y[i] + y[i + (STEPS + 1) * WIDTH] / STEPS as f32;
                }
            }
            _ => {}
        }
    }
}

// Match the pinned arm64 vector exponential used by the SiLU activation.
// Coefficients from SLEEF 3.8, see vendor/voice/NOTICE.md.
pub(super) fn exp(x: f32) -> f32 {
    if x.abs() > 87. {
        return x.exp();
    }
    let q = (x * std::f32::consts::LOG2_E).round_ties_even();
    let s = q.mul_add(-0.693_145_75, x);
    let s = q.mul_add(-1.428_606_8e-6, s);
    let mut u = 0.000_198_527_62_f32;
    for c in [
        0.001_393_043_6,
        f32::from_bits(0x3c08_88a6),
        0.041_666_485,
        1. / 6.,
        0.5,
    ] {
        u = u.mul_add(s, c);
    }
    let scale = f32::from_bits(((q as i32 + 127) as u32) << 23);
    scale * (1. + (s * s).mul_add(u, s))
}

// Four parallel Welford accumulators over each 16x4 block, merging
// adjacent blocks pairwise. The final four lanes are combined in order.
fn moments(x: &[f32]) -> (f32, f32) {
    let mut means = [[0f32; 4]; 16];
    let mut sums = means;
    for (block, chunk) in x.as_chunks::<64>().0.iter().enumerate() {
        for (i, row) in chunk.as_chunks::<4>().0.iter().enumerate() {
            let c = 1. / (i + 1) as f32;
            for (j, &v) in row.iter().enumerate() {
                let d = v - means[block][j];
                means[block][j] = d.mul_add(c, means[block][j]);
                sums[block][j] = d.mul_add(v - means[block][j], sums[block][j]);
            }
        }
    }
    for stride in [1, 2, 4, 8] {
        for start in (0..16).step_by(2 * stride) {
            for j in 0..4 {
                let d = means[start + stride][j] - means[start][j];
                means[start][j] += d * 0.5;
                sums[start][j] = (d * (stride * 16) as f32)
                    .mul_add(d * 0.5, sums[start][j] + sums[start + stride][j]);
            }
        }
    }
    let (mut mean, mut var) = (0., 0.);
    for i in 0..4 {
        let d = means[0][i] - mean;
        let c = 1. / (1 + i) as f32;
        mean = d.mul_add(c, mean);
        var += (d * d * c).mul_add((i * 256) as f32, sums[0][i]);
    }
    (mean, (var / D as f32 + 1e-5).sqrt().recip())
}

#[test]
fn prior_constant_row_and_vector_exponential() {
    let (mean, inv) = moments(&[1.25; D]);
    assert_eq!(mean, 1.25);
    assert_eq!(inv, 1e-5f32.sqrt().recip());
    for x in [-120., -87., -4., -1., 0., 1., 4., 87., 95.] {
        assert!(exp(x).to_bits().abs_diff(x.exp().to_bits()) <= 1);
    }
}

#[test]
fn prior_conditioning_uses_the_step_and_layer() {
    let x = vec![4.; D];
    let mut schedule = vec![0.; 4 * D];
    schedule[2 * D..3 * D].fill(2.);
    schedule[3 * D..].fill(-1.);
    let buffers = [
        RefCell::new(vec![]),
        RefCell::new(x.clone()),
        RefCell::new(vec![1.; D]),
        RefCell::new(vec![2.; D]),
        RefCell::new(schedule),
    ];
    let mut y = vec![0.; D];
    for (slot, value) in [(None, 2.), (Some(0), 2.), (Some(1), 5.)] {
        VoiceOp::Norm(slot).cpu(&mut y, &x, &buffers.each_ref());
        assert_eq!(y, vec![value; D]);
    }
}
