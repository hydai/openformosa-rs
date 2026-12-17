use super::*;
use std::cell::RefCell;
pub(crate) struct Cpu;
type Buffer = RefCell<Vec<f32>>;

impl Storage for Buffer {
    fn read(&self, range: Range<usize>) -> Vec<f32> {
        self.borrow()[range].to_vec()
    }
    fn write(&mut self, values: &[f32]) {
        self.get_mut()[..values.len()].copy_from_slice(values);
    }
    fn clear(&mut self) {
        self.get_mut().fill(0.);
    }
}

impl Engine for Cpu {
    type Buffer = Buffer;
    type Commands<'a> = Cpu;
    fn zeros(&self, count: usize) -> Result<Buffer> {
        Ok(RefCell::new(vec![0.; count]))
    }
    fn upload(&self, data: Vec<f32>) -> Result<Buffer> {
        Ok(RefCell::new(data))
    }
    fn begin(&self) -> Result<Cpu> {
        Ok(Cpu)
    }
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

/// Row-major product, allowing head views into interleaved Q/K/V storage.
fn gemm(
    out: &mut [f32],
    a: &[f32],
    b: &[f32],
    [m, n, k]: [usize; 3],
    [sa, sb, sc]: [usize; 3],
    transpose_b: bool,
    scale: f32,
) {
    fn fits(len: usize, r: usize, c: usize, s: usize) -> bool {
        r > 0
            && c > 0
            && s >= c
            && s <= i32::MAX as usize
            && r <= i32::MAX as usize
            && (r - 1) * s + c <= len
    }
    assert!(fits(a.len(), m, k, sa) && fits(out.len(), m, n, sc));
    assert!(if transpose_b {
        fits(b.len(), n, k, sb)
    } else {
        fits(b.len(), k, n, sb)
    });
    // SAFETY: the checks above validate all strided ranges and i32 dimensions.
    // The exclusive output slice cannot alias either input.
    #[cfg(target_os = "macos")]
    unsafe {
        cblas_sgemm(
            101,
            111,
            if transpose_b { 112 } else { 111 },
            m as i32,
            n as i32,
            k as i32,
            scale,
            a.as_ptr(),
            sa as i32,
            b.as_ptr(),
            sb as i32,
            0.,
            out.as_mut_ptr(),
            sc as i32,
        )
    }
    #[cfg(not(target_os = "macos"))]
    for i in 0..m {
        for j in 0..n {
            out[i * sc + j] = scale
                * (0..k)
                    .map(|t| a[i * sa + t] * b[if transpose_b { j * sb + t } else { t * sb + j }])
                    .sum::<f32>();
        }
    }
}

fn norm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let inv = 1. / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    for ((v, u), s) in out.iter_mut().zip(x).zip(w) {
        *v = u * inv * s;
    }
}

fn rotary(x: &mut [f32], weight: &[f32], angles: &[f32]) {
    let mut q = [0.; 128];
    norm(&mut q, x, weight, 1e-6);
    for i in 0..64 {
        let (c, s) = (angles[i], angles[i + 64]);
        x[i] = q[i] * c - q[i + 64] * s;
        x[i + 64] = q[i + 64] * c + q[i] * s;
    }
}

fn attention(out: &mut [f32], q: &[f32], k: &[f32], v: &[f32], rows: usize, past: usize) {
    let total = rows + past;
    let mut scores = vec![0.; rows * total];
    for head in 0..16 {
        let kv = head / 8 * 128;
        gemm(
            &mut scores,
            &q[head * 128..],
            &k[kv..],
            [rows, total, 128],
            [2048, 256, total],
            true,
            1. / 128f32.sqrt(),
        );
        for (i, row) in scores.chunks_exact_mut(total).enumerate() {
            let (valid, future) = row.split_at_mut(past + i + 1);
            future.fill(0.);
            let max = valid.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for x in valid.iter_mut() {
                *x = (*x - max).exp();
                sum += *x;
            }
            for x in valid {
                *x /= sum;
            }
        }
        gemm(
            &mut out[head * 128..],
            &scores,
            &v[kv..],
            [rows, 128, total],
            [total, 256, 2048],
            false,
            1.,
        );
    }
}

fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

fn conv(data: &mut [f32], state: &mut [f32], weights: &[f32], bias: &[f32]) {
    let width = bias.len();
    for row in data.chunks_exact_mut(width) {
        for (j, v) in row.iter_mut().enumerate() {
            let s = &mut state[4 * j..4 * j + 4];
            s.copy_within(1.., 0);
            s[3] = *v;
            let w = &weights[4 * j..];
            *v = silu(bias[j] + w[0] * s[0] + w[1] * s[1] + w[2] * s[2] + w[3] * s[3]);
        }
    }
}

fn scan(x: &mut [f32], state: &mut [f32], [b, c, dt, z, a, d, bias]: [&[f32]; 7]) {
    for (t, row) in x.as_chunks_mut::<3072>().0.iter_mut().enumerate() {
        for h in 0..24 {
            let raw = dt[t * 24 + h] + bias[h];
            let delta = raw.max(0.) + (-raw.abs()).exp().ln_1p();
            let decay = (-a[h].exp() * delta).exp();
            let group = t * 128 + (h / 12) * 64;
            let bs = &b[group..group + 64];
            let cs = &c[group..group + 64];
            for j in h * 128..h * 128 + 128 {
                let memory = &mut state[j * 64..j * 64 + 64];
                let input = row[j];
                for n in 0..64 {
                    memory[n] = memory[n] * decay + (delta * bs[n]) * input;
                }
                let mut sum = 0.;
                for n in 0..64 {
                    sum += memory[n] * cs[n];
                }
                row[j] = (sum + d[h] * input) * silu(z[t * 3072 + j]);
            }
        }
    }
}

impl Encoder<Buffer> for Cpu {
    fn op(&self, op: Op, b: &[&Buffer]) {
        let out = &mut *b[0].borrow_mut();
        match op {
            Op::Flash(op) => op.cpu(out, b),
            Op::Embed { rows } => {
                let embedding = b[1].borrow();
                for (i, id) in b[2].borrow()[..rows].iter().enumerate() {
                    let start = *id as usize * 1536;
                    out[i * 1536..][..1536].copy_from_slice(&embedding[start..start + 1536]);
                }
            }
            Op::Linear {
                rows,
                inner,
                cols,
                offset,
            } => {
                gemm(
                    &mut out[offset..],
                    &b[1].borrow(),
                    &b[2].borrow(),
                    [rows, cols, inner],
                    [inner, inner, cols],
                    true,
                    1.,
                );
            }
            Op::Norm {
                rows,
                groups,
                offset,
            } => {
                let x = b[1].borrow();
                let w = b[2].borrow();
                for i in 0..rows * groups {
                    let start = i * 1536;
                    norm(
                        &mut out[start..start + 1536],
                        &x[offset + start..offset + start + 1536],
                        &w[i % groups * 1536..],
                        if groups == 2 { 1e-5 } else { 1e-6 },
                    );
                }
            }
            Op::Rotary {
                rows,
                heads,
                offset,
            } => {
                let w = b[1].borrow();
                let angles = b[2].borrow();
                for i in 0..rows * heads {
                    let start = offset + i * 128;
                    rotary(&mut out[start..start + 128], &w, &angles[i / heads * 128..]);
                }
            }
            Op::Attention { rows, past } => attention(
                out,
                &b[1].borrow(),
                &b[2].borrow(),
                &b[3].borrow(),
                rows,
                past,
            ),
            Op::Conv {
                rows,
                width,
                channel,
            } => conv(
                &mut out[..rows * width],
                &mut b[1].borrow_mut()[channel * 4..],
                &b[2].borrow(),
                &b[3].borrow(),
            ),
            Op::Scan { rows } => scan(
                &mut out[..rows * 3072],
                &mut b[1].borrow_mut(),
                [
                    &b[2].borrow(),
                    &b[3].borrow(),
                    &b[4].borrow(),
                    &b[5].borrow(),
                    &b[6].borrow(),
                    &b[7].borrow(),
                    &b[8].borrow(),
                ],
            ),
            Op::Swiglu { count } => {
                for (y, u) in out[..count].iter_mut().zip(b[1].borrow().iter()) {
                    *y = silu(*y) * u;
                }
            }
            Op::Add { count } => {
                for (y, u) in out[..count].iter_mut().zip(b[1].borrow().iter()) {
                    *y += u;
                }
            }
            Op::Last { offset } => out.copy_from_slice(&b[1].borrow()[offset..offset + 1536]),
        }
    }
    fn finish(self) -> Result<Timing> {
        Ok(Timing::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strided_attention_is_causal_and_grouped() {
        let q = vec![0.; 2 * 2048];
        let k = vec![0.; 2 * 256];
        let mut v = vec![0.; 2 * 256];
        for (i, head) in v.chunks_mut(128).enumerate() {
            head.fill(i as f32);
        }
        let mut result = vec![0.; 4096];
        attention(&mut result, &q, &k, &v, 2, 0);
        for (i, head) in result.as_chunks::<1024>().0.iter().enumerate() {
            assert!(head.iter().all(|x| *x == (i / 2 + i % 2) as f32));
        }
        let mut token = vec![0.; 2048];
        attention(&mut token, &q, &k, &v, 1, 1);
        assert_eq!(&result[2048..], token);
    }
    #[test]
    fn rotary_split_halves_and_zero_norm() {
        let mut x = [0.; 128];
        let w = [1.; 128];
        let mut angles = [0.; 128];
        angles[64..].fill(1.);
        rotary(&mut x, &w, &angles);
        assert_eq!(x, [0.; 128]);
        x[0] = 1.;
        rotary(&mut x, &w, &angles);
        assert!((x[64] - (1. / 128f32 + 1e-6).sqrt().recip()).abs() < 1e-5);
        assert_eq!(x[0], 0.);
        assert!(silu(-1000.).is_finite());
    }
    #[test]
    fn convolution_and_scan_keep_history() {
        let mut mem = [0.; 4];
        let mut a = [1., 2., 3., 4., 5.];
        let mut b = a;
        let weights = [1., 2., 3., 4.];
        conv(&mut a, &mut mem, &weights, &[0.]);
        let mut hist = [0.; 4];
        for row in b.chunks_mut(1) {
            conv(row, &mut hist, &weights, &[0.]);
        }
        assert_eq!(a, b);
        assert_eq!(hist, [2., 3., 4., 5.]);
        let mut x = vec![1.; 6144];
        let mut state = vec![0.; 3072 * 64];
        scan(
            &mut x,
            &mut state,
            [
                &[1.; 256],
                &[1.; 256],
                &[0.; 48],
                &[1.; 6144],
                &[0.; 24],
                &[1.; 24],
                &[0.; 24],
            ],
        );
        let delta = 2f32.ln();
        assert!((state[0] - 1.5 * delta).abs() < 1e-6);
        assert!((x[3072] - (1. + 64. * delta * 1.5) * silu(1.)).abs() < 1e-4);
    }
}
