//! Non-matrix operations of a single Flash stage. Each encoder command
//! receives slices of its preallocated buffers in graph order, output first.
use std::cell::RefCell;

#[derive(Clone, Copy, Debug)]
pub(crate) enum FlashOp {
    // Add the final CTC bias and reduce only rows not yet committed.
    Greedy {
        first: usize,
        rows: usize,
    },
    Append {
        offset: usize,
        count: usize,
    },
    Bias {
        rows: usize,
        width: usize,
        silu: bool,
    },
    Layer {
        rows: usize,
    },
    Condition {
        rows: usize,
        tokens: usize,
    },
    Modulate {
        rows: usize,
    },
    Attention {
        past: usize,
        rows: usize,
    },
    Gate {
        rows: usize,
    },
    Glu {
        rows: usize,
    },
    Depth {
        past: usize,
        rows: usize,
    },
    HalfAdd {
        rows: usize,
    },
}

fn softmax(scores: &mut [f32]) {
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for x in scores.iter_mut() {
        *x = (*x - peak).exp();
        sum += *x;
    }
    for x in scores {
        *x /= sum;
    }
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn swish(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

impl FlashOp {
    pub(crate) fn cpu(self, out: &mut [f32], b: &[&RefCell<Vec<f32>>]) {
        let x = b[1].borrow();
        match self {
            Self::Greedy { first, rows } => {
                let bias = b[2].borrow();
                for (id, row) in out.iter_mut().zip(
                    x.as_chunks::<{ super::CLASSES }>()
                        .0
                        .iter()
                        .skip(first)
                        .take(rows),
                ) {
                    let scores = std::array::from_fn(|i| row[i] + bias[i]);
                    *id = if scores.iter().all(|x| x.is_finite()) {
                        super::argmax(&scores) as f32
                    } else {
                        -1.
                    };
                }
            }
            Self::Append { offset, count } => {
                out[offset..offset + count].copy_from_slice(&x[..count])
            }
            Self::Bias { rows, width, silu } => {
                for row in out[..rows * width].chunks_exact_mut(width) {
                    for (v, bias) in row.iter_mut().zip(x.iter()) {
                        *v += bias;
                        if silu {
                            *v = swish(*v);
                        }
                    }
                }
            }
            Self::Layer { rows } => {
                let weight = b[2].borrow();
                let bias = b[3].borrow();
                for (row, src) in out[..rows * 640]
                    .as_chunks_mut::<640>()
                    .0
                    .iter_mut()
                    .zip(x.as_chunks::<640>().0)
                {
                    let mean = src.iter().sum::<f32>() / 640.;
                    let var = src.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 640.;
                    let inv = (var + 1e-5).sqrt().recip();
                    for j in 0..640 {
                        row[j] = (src[j] - mean) * inv * weight[j] + bias[j];
                    }
                }
            }
            Self::Condition { rows, tokens } => {
                let key = b[2].borrow();
                let value = b[3].borrow();
                let mut scores = vec![0.; tokens];
                for i in 0..rows {
                    let query = &x[i * 384..i * 384 + 384];
                    for (j, s) in scores.iter_mut().enumerate() {
                        *s = dot(query, &key[j * 384..][..384]) / 384f32.sqrt();
                    }
                    softmax(&mut scores);
                    let dest = &mut out[i * 384..][..384];
                    dest.fill(0.);
                    for (&s, v) in scores.iter().zip(value.as_chunks::<384>().0) {
                        for j in 0..384 {
                            dest[j] += s * v[j];
                        }
                    }
                }
            }
            Self::Modulate { rows } => {
                let beta = b[2].borrow();
                for i in 0..rows * 640 {
                    let q = &mut out[i / 640 * 1920 + i % 640];
                    *q = *q * (1. + 0.1 * x[i].tanh()) + 0.1 * beta[i].tanh();
                }
            }
            Self::Attention { rows, past } => {
                let geometry = b[2].borrow();
                let slopes = b[3].borrow();
                let mut storage = vec![0.; past + rows];
                for head in 0..10 {
                    let slope = slopes[head].max(0.) + (-slopes[head].abs()).exp().ln_1p();
                    for i in past..past + rows {
                        let start = geometry[i * 3] as usize;
                        let end = geometry[i * 3 + 1] as usize;
                        let time = geometry[i * 3 + 2];
                        let scores = &mut storage[..end - start];
                        let q = &x[i * 1920 + head * 64..][..64];
                        for (j, s) in (start..end).zip(scores.iter_mut()) {
                            let key = &x[j * 1920 + 640 + head * 64..][..64];
                            *s = dot(q, key) * 0.125
                                - slope * ((time - geometry[j * 3 + 2]).abs() / 24000.);
                        }
                        softmax(scores);
                        let dest = &mut out[(i - past) * 640 + head * 64..][..64];
                        dest.fill(0.);
                        for (j, &s) in (start..end).zip(scores.iter()) {
                            let value = &x[j * 1920 + 1280 + head * 64..][..64];
                            for d in 0..64 {
                                dest[d] += s * value[d];
                            }
                        }
                    }
                }
            }
            Self::Gate { rows } => {
                let gate = b[2].borrow();
                let bias = b[3].borrow()[0];
                for i in 0..rows {
                    let scale = 1. + 0.1 * (gate[i] + bias).tanh();
                    for j in i * 640..(i + 1) * 640 {
                        out[j] += x[j] * scale;
                    }
                }
            }
            Self::Glu { rows } => {
                for i in 0..rows {
                    let input = &x[i * 1280..][..1280];
                    for j in 0..640 {
                        out[i * 640 + j] = input[j] / (1. + (-input[j + 640]).exp());
                    }
                }
            }
            Self::Depth { rows, past } => {
                let weight = b[2].borrow();
                let bias = b[3].borrow();
                for i in 0..rows {
                    for j in 0..640 {
                        let mut value = bias[j];
                        for k in 0..31.min(past + i + 1) {
                            value += weight[j * 31 + 30 - k] * x[(past + i - k) * 640 + j];
                        }
                        out[i * 640 + j] = swish(value);
                    }
                }
            }
            Self::HalfAdd { rows } => {
                for (v, &u) in out[..rows * 640].iter_mut().zip(x.iter()) {
                    *v += 0.5 * u;
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn dispatch(self) -> (&'static str, [usize; 4], usize) {
        match self {
            Self::Greedy { first, rows } => {
                ("flash_greedy", [first, super::CLASSES, 0, 0], rows * 32)
            }
            Self::Bias { rows, width, silu } => (
                "flash_bias",
                [rows, width, usize::from(silu), 0],
                rows * width,
            ),
            Self::Layer { rows } => ("flash_norm", [0; 4], rows * 32),
            Self::Condition { rows, tokens } => ("flash_condition", [tokens, 0, 0, 0], rows * 32),
            Self::Modulate { rows } => ("flash_modulate", [0; 4], rows * 640),
            Self::Append { offset, count } => ("flash_append", [offset, 0, 0, 0], count),
            Self::Attention { rows, past } => ("flash_attention", [past, 0, 0, 0], rows * 10 * 32),
            Self::Gate { rows } => ("flash_gate", [0; 4], rows * 640),
            Self::Glu { rows } => ("flash_glu", [0; 4], rows * 640),
            Self::Depth { rows, past } => ("flash_depth", [past, 0, 0, 0], rows * 640),
            Self::HalfAdd { rows } => ("flash_half_add", [0; 4], rows * 640),
        }
    }
}
