//! Extra operations for the sliding Barbet layers and the acoustic MiniCPM networks.
use crate::ops::cpu::gemm;
use std::cell::RefCell;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Primitive {
    Rms(usize, usize),
    Rope(usize, usize, usize),
    // Independent, bidirectional sequences (positive and CFG reference).
    Local(usize, usize),
    // Causal sliding window. The current token counts towards its size.
    Window(usize, usize, usize),
}
impl Primitive {
    #[cfg(target_os = "macos")]
    pub(crate) fn dispatch(self) -> (&'static str, [usize; 4], usize) {
        match self {
            Self::Rms(n, d) => ("magpie_rms", [n, d, 0, 0], n * 32),
            Self::Rope(n, h, len) => ("magpie_rope", [n, h, len, 0], n * h * 32),
            Self::Local(n, len) => ("magpie_attention", [n, 0, len, 0], n * 16 * 32),
            Self::Window(n, past, width) => ("magpie_attention", [n, past, 0, width], n * 16 * 32),
        }
    }
    pub(crate) fn cpu(self, out: &mut [f32], buffers: &[&RefCell<Vec<f32>>]) {
        let a = buffers[1].borrow();
        match self {
            Self::Rms(n, d) => {
                let weight = buffers[2].borrow();
                for (x, y) in a[..n * d].chunks_exact(d).zip(out.chunks_exact_mut(d)) {
                    let s = (x.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-5)
                        .sqrt()
                        .recip();
                    for ((y, v), w) in y.iter_mut().zip(x).zip(weight.iter()) {
                        *y = v * s * w;
                    }
                }
            }
            Self::Rope(n, h, len) => {
                for (i, x) in out[..n * h * 128]
                    .as_chunks_mut::<128>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    let pos = &a[(i / h % len) * 128..];
                    for j in 0..64 {
                        let (u, v) = (x[j], x[64 + j]);
                        x[j] = u * pos[j] - v * pos[j + 64];
                        x[j + 64] = v * pos[j] + u * pos[j + 64];
                    }
                }
            }
            Self::Local(n, len) => {
                let k = buffers[2].borrow();
                let v = buffers[3].borrow();
                for i in (0..n).step_by(len) {
                    attention(
                        &mut out[i * 2048..],
                        &a[i * 2048..],
                        &k[i * 256..],
                        &v[i * 256..],
                        len,
                        0,
                        0,
                    );
                }
            }
            Self::Window(n, past, width) => attention(
                out,
                &a,
                &buffers[2].borrow(),
                &buffers[3].borrow(),
                n,
                past,
                width,
            ),
        }
    }
}

fn attention(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    past: usize,
    window: usize,
) {
    let m = past + n;
    let mut scores = vec![0.; n * m];
    for head in 0..16 {
        let kv = head / 8 * 128;
        gemm(
            &mut scores,
            &q[head * 128..],
            &k[kv..],
            [n, m, 128],
            [2048, 256, m],
            true,
            128f32.sqrt().recip(),
        );
        for (row, s) in scores.chunks_exact_mut(m).enumerate() {
            let end = if window > 0 { past + row + 1 } else { m };
            let start = if window > 0 {
                end.saturating_sub(window)
            } else {
                0
            };
            s[..start].fill(0.);
            s[end..].fill(0.);
            let valid = &mut s[start..end];
            let peak = valid.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.;
            for t in valid.iter_mut() {
                *t = (*t - peak).exp();
                total += *t;
            }
            for t in valid {
                *t /= total;
            }
        }
        gemm(
            &mut out[head * 128..],
            &scores,
            &v[kv..],
            [n, 128, m],
            [m, 256, 2048],
            false,
            1.,
        );
    }
}

#[test]
fn window_evicts_old_keys_and_excludes_future() {
    let mut out = vec![0.; 4096];
    let mut v = vec![0.; 4 * 256];
    for (i, row) in v.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        row.fill((i + 1) as f32);
    }
    attention(&mut out, &[0.; 4096], &[0.; 1024], &v, 2, 2, 2);
    assert!(out[..2048].iter().all(|&x| x == 2.5));
    assert!(out[2048..].iter().all(|&x| x == 3.5));
}
