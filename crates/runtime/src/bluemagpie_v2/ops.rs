//! V2 operators on contiguous feature rows. The two halves of
//! a guidance batch are separate time sequences, including at odd lengths.
use std::cell::RefCell;
pub(super) const D: usize = 1024;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Activation {
    Linear,
    Silu,
    Gelu,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SpeechOp {
    Voice(super::voice_ops::VoiceOp),
    TimingAttention(usize),
    Norm {
        rows: usize,
        codec: bool,
        width: usize,
    },
    Conv {
        frames: usize,
        dilation: usize,
        width: usize,
        batch: usize,
    }, // dilation 0 selects 7 codec taps
    Bias {
        rows: usize,
        width: usize,
        act: Activation,
    },
    Inject {
        frames: usize,
        layer: usize,
    },
    Skip {
        rows: usize,
        codec: bool,
        width: usize,
    },
    // Active rows before padding. Metal rounds the dispatch grid up to 16 rows.
    FlowGemm {
        rows: usize,
        inner: usize,
        cols: usize,
    },
    // Short first projection only. Bind output, input, weight, bias.
    FlowSilu {
        rows: usize,
    },
    Pack(usize),
    Merge(usize),
}
impl SpeechOp {
    #[cfg(target_os = "macos")]
    pub(crate) fn dispatch(self) -> (&'static str, [usize; 4], usize) {
        match self {
            Self::Voice(op) => op.dispatch(),
            Self::FlowGemm { rows, inner, cols } => ("v2_flow_gemm", [rows, inner, cols, 0], 0),
            Self::FlowSilu { rows } => ("v2_flow_silu", [rows, D, 4 * D, 0], 0),
            Self::TimingAttention(n) => ("v2_timing_attention", [n, 0, 0, 0], n * 6 * 32),
            Self::Norm { rows, codec, width } => {
                ("v2_norm", [rows, codec as usize, width / 4, 0], rows * 32)
            }
            Self::Conv {
                frames,
                dilation,
                width,
                batch,
            } => (
                "v2_conv",
                [frames, dilation, width / 4, 0],
                frames * width / 4 * batch,
            ),
            Self::Bias { rows, width, act } => {
                ("v2_bias", [rows, width, act as usize, 0], rows * width / 4)
            }
            Self::Inject { frames, layer } => {
                ("v2_inject", [frames, layer, 0, 0], frames * 2 * D / 4)
            }
            Self::Skip { rows, codec, width } => (
                "v2_skip",
                [rows, codec as usize, width / 4, 0],
                rows * width / 4,
            ),
            Self::Pack(n) => ("v2_pack", [n, 0, 0, 0], n.next_multiple_of(2) * 2 * D / 4),
            Self::Merge(n) => ("v2_merge", [n, 0, 0, 0], n * 2 * D / 4),
        }
    }

    pub(crate) fn cpu(self, y: &mut [f32], b: &[&RefCell<Vec<f32>>]) {
        let a = b[1].borrow();
        let w = |i: usize| b[i].borrow();
        match self {
            Self::Voice(op) => op.cpu(y, &a, b),
            Self::FlowGemm { .. } | Self::FlowSilu { .. } => {
                unreachable!("TensorOps operation on CPU")
            }
            Self::TimingAttention(n) => timing_attention(y, &a, n),
            Self::Norm { rows, codec, width } => {
                let (weight, bias) = (w(2), w(3));
                let eps = if codec { 1e-6 } else { 1e-5 };
                for (x, dst) in a
                    .chunks_exact(width)
                    .zip(y.chunks_exact_mut(width))
                    .take(rows)
                {
                    let mean = (x.iter().map(|v| f64::from(*v)).sum::<f64>() / width as f64) as f32;
                    let var =
                        x.iter().map(|v| f64::from(*v - mean).powi(2)).sum::<f64>() / width as f64;
                    let inv = (var as f32 + eps).sqrt().recip();
                    for i in 0..width {
                        dst[i] = (x[i] - mean) * inv * weight[i] + bias[i];
                    }
                }
            }
            Self::Conv {
                frames,
                dilation,
                width,
                batch,
            } => {
                let (weight, bias) = (w(2), w(3));
                let taps = if dilation == 0 { 7 } else { 3 };
                for r in 0..frames * batch {
                    let row = &mut y[r * width..][..width];
                    row.copy_from_slice(&bias);
                    for t in 0..taps {
                        let lag = (taps - 1 - t) * dilation.max(1);
                        if lag > r % frames {
                            continue;
                        }
                        let input = &a[(r - lag) * width..];
                        let scale = &weight[t * width..];
                        for j in 0..width {
                            row[j] += input[j] * scale[j];
                        }
                    }
                }
            }
            Self::Bias { rows, width, act } => {
                for row in y.chunks_exact_mut(width).take(rows) {
                    for (v, bias) in row.iter_mut().zip(a.iter()) {
                        let x = *v + bias;
                        *v = match act {
                            Activation::Linear => x,
                            Activation::Silu => x / (1. + (-x).exp()),
                            Activation::Gelu => {
                                x * 0.5 * (1. + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
                            }
                        }
                    }
                }
            }
            Self::Inject { frames, layer } => {
                for (r, row) in y
                    .as_chunks_mut::<D>()
                    .0
                    .iter_mut()
                    .take(2 * frames)
                    .enumerate()
                {
                    let start = (layer * 2 + r / frames) * D;
                    for (v, add) in row.iter_mut().zip(&a[start..]) {
                        *v += add;
                    }
                }
            }
            Self::Skip { rows, codec, width } => {
                let bias = w(2);
                let gamma = codec.then(|| w(3));
                for r in 0..rows {
                    for j in 0..width {
                        let i = r * width + j;
                        y[i] += (a[i] + bias[j]) * gamma.as_ref().map_or(1., |g| g[j]);
                    }
                }
            }
            Self::Pack(n) => {
                let stride = n.next_multiple_of(2) * D;
                for branch in 0..2 {
                    let dst = &mut y[branch * stride..][..stride];
                    dst[..n * D].copy_from_slice(&a[branch * n * D..][..n * D]);
                    dst[n * D..].fill(0.);
                }
            }
            Self::Merge(n) => {
                let bias = w(2);
                for row in 0..2 * n {
                    let r = row % n;
                    let s = row / n * n.next_multiple_of(2) + r;
                    for j in 0..D {
                        y[row * D + j] += a[s * D + j] + bias[r % 2 * D + j];
                    }
                }
            }
        }
    }
}

// The timing model attends to all real positions, including the leading BOS.
// Projected Q, K and V are adjacent in each row, with six 64-wide heads each.
fn timing_attention(out: &mut [f32], qkv: &[f32], n: usize) {
    let mut scores = vec![0.; n];
    let rows = &qkv.as_chunks::<1152>().0[..n];
    for (q, dst) in rows.iter().zip(out.as_chunks_mut::<384>().0) {
        for (h, y) in dst.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let offset = h * 64;
            let query = &q[offset..offset + 64];
            let mut max = f32::NEG_INFINITY;
            for (s, row) in scores.iter_mut().zip(rows) {
                let key = &row[384 + offset..];
                *s = query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * 0.125;
                max = max.max(*s);
            }
            let mut sum = 0.;
            y.fill(0.);
            for (s, row) in scores.iter().zip(rows) {
                let p = (s - max).exp();
                sum += p;
                for (v, x) in y.iter_mut().zip(&row[768 + offset..]) {
                    *v += p * x;
                }
            }
            for v in y {
                *v /= sum;
            }
        }
    }
}

#[test]
fn timing_sees_future_heads_but_ignores_padding() {
    let mut qkv = vec![0.; 3 * 1152];
    for h in 0..6 {
        qkv[1152 + 768 + 64 * h] = (2 * h + 2) as f32;
    }
    qkv[2304..].fill(f32::NAN);
    let mut out = [0.; 768];
    timing_attention(&mut out, &qkv, 2);
    for row in out.as_chunks::<384>().0 {
        for h in 0..6 {
            assert_eq!(row[64 * h], (h + 1) as f32);
        }
    }
}

#[test]
fn odd_pair_boundary_and_causal_reset() {
    let n = 3;
    let values = RefCell::new((1..=6).flat_map(|i| vec![i as f32; D]).collect());
    let dummy = RefCell::new(vec![]);
    let mut x = vec![-1.; 8 * D];
    let rows = |x: &[f32]| {
        x.as_chunks::<D>()
            .0
            .iter()
            .map(|r| r[0])
            .collect::<Vec<_>>()
    };
    SpeechOp::Pack(n).cpu(&mut x, &[&dummy, &values]);
    assert_eq!(rows(&x), [1., 2., 3., 0., 4., 5., 6., 0.]);
    let mut y = vec![0.; 6 * D];
    let bias = RefCell::new(vec![0.; 2 * D]);
    SpeechOp::Merge(n).cpu(&mut y, &[&dummy, &RefCell::new(x), &bias]);
    assert_eq!(y, *values.borrow());
    let weights = RefCell::new(vec![1.; 3 * D]);
    SpeechOp::Conv {
        frames: n,
        dilation: 2,
        width: D,
        batch: 2,
    }
    .cpu(
        &mut y,
        &[&dummy, &values, &weights, &RefCell::new(vec![0.; D])],
    );
    assert_eq!(rows(&y), [1., 2., 4., 4., 5., 10.]);
}
