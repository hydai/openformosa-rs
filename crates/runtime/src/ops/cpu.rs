use super::*;
use std::cell::RefCell;
pub(crate) struct Cpu;

/// Split independent rows only. Keep reductions within a row in their original
/// order, and do not involve the Rayon pool for small buffers.
pub(crate) fn for_rows(
    values: &mut [f32],
    width: usize,
    visit: impl Fn(usize, &mut [f32]) + Send + Sync,
) {
    use rayon::prelude::*;
    debug_assert!(values.len().is_multiple_of(width));
    if values.len() < 32 * 1024 || rayon::current_num_threads() == 1 {
        for (i, row) in values.chunks_exact_mut(width).enumerate() {
            visit(i, row);
        }
    } else {
        values
            .par_chunks_exact_mut(width)
            .with_min_len(8192usize.div_ceil(width))
            .enumerate()
            .for_each(|(i, row)| visit(i, row));
    }
}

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
pub(crate) fn gemm(
    out: &mut [f32],
    a: &[f32],
    b: &[f32],
    [m, n, k]: [usize; 3],
    [sa, sb, sc]: [usize; 3],
    transpose_b: bool,
    scale: f32,
) {
    gemm_into::<false, false>(out, a, b, [m, n, k], [sa, sb, sc], transpose_b, scale)
}

/// When ACCUMULATE is set, start the product with the existing output
/// (e.g. the channel bias in an AudioSeal convolution).
pub(crate) fn gemm_into<const ACCUMULATE: bool, const TRANSPOSE_A: bool>(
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
    assert!(fits(out.len(), m, n, sc));
    assert!(if TRANSPOSE_A {
        fits(a.len(), k, m, sa)
    } else {
        fits(a.len(), m, k, sa)
    });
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
            if TRANSPOSE_A { 112 } else { 111 },
            if transpose_b { 112 } else { 111 },
            m as i32,
            n as i32,
            k as i32,
            scale,
            a.as_ptr(),
            sa as i32,
            b.as_ptr(),
            sb as i32,
            if ACCUMULATE { 1. } else { 0. },
            out.as_mut_ptr(),
            sc as i32,
        )
    }
    #[cfg(not(target_os = "macos"))]
    for i in 0..m {
        for j in 0..n {
            let value = scale
                * (0..k)
                    .map(|t| {
                        a[if TRANSPOSE_A { t * sa + i } else { i * sa + t }]
                            * b[if transpose_b { j * sb + t } else { t * sb + j }]
                    })
                    .sum::<f32>();
            if ACCUMULATE {
                out[i * sc + j] += value;
            } else {
                out[i * sc + j] = value;
            }
        }
    }
}

/// Released V2 uses FP32 reductions but stores intermediate results as BF16.
/// Round once per tensor operation, including ties to the even mantissa.
#[inline]
fn cast<const BF: bool>(x: f32) -> f32 {
    if !BF || !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

// Match the four FP32 vectors accumulated per iteration in the pinned CPU
// model. Narrowing the reciprocal to BF16 makes the reduction order visible.
fn mixed_squares(x: &[f32]) -> f32 {
    debug_assert!(x.len().is_multiple_of(16));
    let mut columns = [0_f32; 16];
    for block in x.chunks(256) {
        let mut part = [0_f32; 16];
        for row in block.as_chunks::<16>().0 {
            for i in 0..16 {
                part[i] += row[i] * row[i];
            }
        }
        for (dst, src) in columns.iter_mut().zip(part) {
            *dst += src;
        }
    }
    let mut sum = 0.;
    for i in 0..4 {
        sum += columns[i] + columns[i + 4] + columns[i + 8] + columns[i + 12];
    }
    sum
}

fn norm<const BF: bool>(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let sum = if BF {
        mixed_squares(x)
    } else {
        x.iter().map(|v| v * v).sum::<f32>()
    };
    let inv = 1. / (sum / x.len() as f32 + eps).sqrt();
    for ((v, u), s) in out.iter_mut().zip(x).zip(w) {
        *v = cast::<BF>(cast::<BF>(u * inv) * s);
    }
}

fn rotary<const BF: bool>(x: &mut [f32], weight: &[f32], angles: &[f32]) {
    let mut q = [0.; 128];
    norm::<BF>(&mut q, x, weight, 1e-6);
    for i in 0..64 {
        let bf = cast::<BF>;
        let (c, s) = (bf(angles[i]), bf(angles[i + 64]));
        x[i] = bf(bf(q[i] * c) - bf(q[i + 64] * s));
        x[i + 64] = bf(bf(q[i + 64] * c) + bf(q[i] * s));
    }
}

// Match the 32-lane reduction observed for the pinned arm64 BF16 matmul.
fn mixed_dot(x: &[f32], w: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), w.len());
    debug_assert!(x.len().is_multiple_of(32));
    let mut acc = [0f32; 32];
    for (x, w) in x.as_chunks::<32>().0.iter().zip(w.as_chunks::<32>().0) {
        for i in 0..32 {
            acc[i] += x[i] * w[i];
        }
    }
    for d in [16, 8, 4] {
        for i in 0..d {
            acc[i] += acc[i + d];
        }
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

// Vector exponential for complete four-key groups. The Arm polynomial and
// range reduction match the implementation in the pinned PyTorch headers.
// See vendor/attention/NOTICE.md. Inputs have already had their max removed.
fn attention_exp(x: f32) -> f32 {
    if !(-87.3..=0.).contains(&x) {
        return x.exp();
    }
    let n = (x * std::f32::consts::LOG2_E).round();
    let r = n.mul_add(-f32::from_bits(0x3f31_7200), x);
    let r = n.mul_add(-f32::from_bits(0x35bf_be8e), r);
    let a = r.mul_add(f32::from_bits(0x3c07_2010), f32::from_bits(0x3d2b_9f17));
    let b = r.mul_add(f32::from_bits(0x3e2a_af33), f32::from_bits(0x3eff_fedb));
    let r2 = r * r;
    let poly = r2.mul_add(r2.mul_add(a, b), r * f32::from_bits(0x3f7f_fff6));
    f32::from_bits(((n as i32 + 127) as u32) << 23) * (1. + poly)
}

// The reference's attention products and dense projections have different
// reduction trees. Keep only one score row and never read masked K/V.
fn mixed_attention(out: &mut [f32], q: &[f32], k: &[f32], v: &[f32], rows: usize, past: usize) {
    let total = rows + past;
    let mut scores = vec![0.; total];
    for head in 0..16 {
        let kv = head / 8 * 128;
        for i in 0..rows {
            let start = i * 2048 + head * 128;
            let query = &q[start..start + 128];
            let valid = &mut scores[..=past + i];
            let mut peak = f32::NEG_INFINITY;
            for (j, score) in valid.iter_mut().enumerate() {
                let mut dot = [0.; 4];
                for (l, &x) in query.iter().enumerate() {
                    dot[l % 4] += x * k[j * 256 + kv + l];
                }
                *score = dot.iter().sum::<f32>() * (1. / 128f32.sqrt());
                peak = peak.max(*score);
            }
            let end = valid.len();
            let mut sums = [0.; 4];
            let mut acc = [[0.; 128]; 4];
            let full = (total / 4 * 4).min(end);
            for (j, score) in valid.iter_mut().enumerate() {
                let x = *score - peak;
                *score = if j < end / 4 * 4 {
                    attention_exp(x)
                } else {
                    x.exp()
                };
                if j < full {
                    sums[j % 4] += *score;
                }
                let w = cast::<true>(*score);
                for (dst, &value) in acc[j % 4].iter_mut().zip(&v[j * 256 + kv..]) {
                    *dst += w * value;
                }
            }
            let den = (sums[0] + sums[2]) + (sums[1] + sums[3]);
            let inv = valid[full..].iter().fold(den, |s, v| s + v).recip();
            for j in 0..128 {
                let num = acc[0][j] + acc[1][j] + acc[2][j] + acc[3][j];
                out[start + j] = cast::<true>(num * inv);
            }
        }
    }
}

fn attention<const BF: bool>(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    past: usize,
) {
    if BF {
        return mixed_attention(out, q, k, v, rows, past);
    }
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

fn conv<const BF: bool>(data: &mut [f32], state: &mut [f32], weights: &[f32], bias: &[f32]) {
    let width = bias.len();
    for row in data.chunks_exact_mut(width) {
        for (j, v) in row.iter_mut().enumerate() {
            let s = &mut state[4 * j..4 * j + 4];
            s.copy_within(1.., 0);
            s[3] = *v;
            let w = &weights[4 * j..];
            *v = cast::<BF>(silu(cast::<BF>(
                bias[j] + w[0] * s[0] + w[1] * s[1] + w[2] * s[2] + w[3] * s[3],
            )));
        }
    }
}

fn scan<const BF: bool>(x: &mut [f32], state: &mut [f32], [b, c, dt, z, a, d, bias]: [&[f32]; 7]) {
    for (t, row) in x.as_chunks_mut::<3072>().0.iter_mut().enumerate() {
        for h in 0..24 {
            let bf = cast::<BF>;
            let raw = bf(dt[t * 24 + h] + bf(bias[h]));
            let delta = bf(raw.max(0.) + (-raw.abs()).exp().ln_1p());
            let decay = bf(bf(-bf(a[h].exp()) * delta).exp());
            let group = t * 128 + (h / 12) * 64;
            let bs = &b[group..group + 64];
            let cs = &c[group..group + 64];
            for j in h * 128..h * 128 + 128 {
                let memory = &mut state[j * 64..j * 64 + 64];
                let input = row[j];
                for n in 0..64 {
                    memory[n] = bf(bf(memory[n] * decay) + bf(bf(delta * bs[n]) * input));
                }
                let mut sum = 0.;
                for n in 0..64 {
                    sum += bf(memory[n] * cs[n]);
                }
                row[j] = bf(bf(bf(sum) + bf(bf(d[h]) * input)) * bf(silu(z[t * 3072 + j])));
            }
        }
    }
}

/// The mixed encoder is only constructed for the frozen V2 text graph.
pub(crate) struct MixedCpu;
impl Engine for MixedCpu {
    type Buffer = Buffer;
    type Commands<'a> = Self;
    fn zeros(&self, n: usize) -> Result<Buffer> {
        Cpu.zeros(n)
    }
    fn upload(&self, data: Vec<f32>) -> Result<Buffer> {
        Cpu.upload(data)
    }
    fn begin(&self) -> Result<Self> {
        Ok(Self)
    }
}

impl Encoder<Buffer> for MixedCpu {
    fn op(&self, op: Op, b: &[&Buffer]) {
        execute::<true>(op, b)
    }
    fn finish(self) -> Result<Timing> {
        Ok(Timing::default())
    }
}
impl Encoder<Buffer> for Cpu {
    fn op(&self, op: Op, b: &[&Buffer]) {
        execute::<false>(op, b)
    }
    fn finish(self) -> Result<Timing> {
        Ok(Timing::default())
    }
}

fn execute<const BF: bool>(op: Op, b: &[&Buffer]) {
    let out = &mut *b[0].borrow_mut();
    match op {
        Op::DecodeLinear { rows, inner, cols } => {
            gemm(
                out,
                &b[1].borrow(),
                &b[2].borrow(),
                [rows, cols, inner],
                [inner, inner, cols],
                true,
                1.,
            );
        }
        Op::CopyRange { src, dst, count } => {
            out[dst..dst + count].copy_from_slice(&b[1].borrow()[src..src + count])
        }
        Op::Flash(op) => op.cpu(out, b),
        Op::Magpie(op) => op.cpu(out, b),
        Op::Speech(op) => op.cpu(out, b),
        #[cfg(feature = "ocr")]
        Op::Vision(op) => op.cpu(out, b),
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
            if BF {
                let x = b[1].borrow();
                let w = b[2].borrow();
                for (src, dst) in x
                    .chunks_exact(inner)
                    .zip(out[offset..].chunks_exact_mut(cols))
                    .take(rows)
                {
                    for (tile, group) in dst.chunks_mut(32).enumerate() {
                        let margin =
                            group.iter().fold(0_f32, |a, &v| a.max(v.abs())) * (32. * f32::EPSILON);
                        for (lane, y) in group.iter_mut().enumerate() {
                            let midpoint = f32::from_bits((y.to_bits() & 0xffff0000) | 0x8000);
                            *y = if *y != 0. && (*y - midpoint).abs() <= margin {
                                let j = (tile * 32 + lane) * inner;
                                cast::<true>(mixed_dot(src, &w[j..j + inner]))
                            } else {
                                cast::<true>(*y)
                            };
                        }
                    }
                }
            }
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
                norm::<BF>(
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
                rotary::<BF>(&mut out[start..start + 128], &w, &angles[i / heads * 128..]);
            }
        }
        Op::Attention { rows, past } => {
            attention::<BF>(
                out,
                &b[1].borrow(),
                &b[2].borrow(),
                &b[3].borrow(),
                rows,
                past,
            );
        }
        Op::Conv {
            rows,
            width,
            channel,
        } => conv::<BF>(
            &mut out[..rows * width],
            &mut b[1].borrow_mut()[channel * 4..],
            &b[2].borrow(),
            &b[3].borrow(),
        ),
        Op::Scan { rows } => scan::<BF>(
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
                *y = cast::<BF>(cast::<BF>(silu(*y)) * u);
            }
        }
        Op::Add { count } => {
            for (y, u) in out[..count].iter_mut().zip(b[1].borrow().iter()) {
                *y = cast::<BF>(*y + u);
            }
        }
        Op::Copy { offset, count } => {
            out[..count].copy_from_slice(&b[1].borrow()[offset..offset + count])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bf16_rounds_midpoints_to_even() {
        for (bits, rounded) in [
            (0x3f80_8000, 0x3f80_0000),
            (0x3f81_8000, 0x3f82_0000),
            (0x3f80_8001, 0x3f81_0000),
            (0xbf81_8000, 0xbf82_0000),
            (0x8000_0001, 0x8000_0000),
        ] {
            let x = f32::from_bits(bits);
            assert_eq!(cast::<true>(x).to_bits(), rounded);
            assert_eq!(cast::<false>(x).to_bits(), bits);
        }
        assert!(cast::<true>(f32::NAN).is_nan());
    }

    #[test]
    fn mixed_projection_and_snapshot_preserve_boundaries() {
        let src = Cpu.upload(vec![1.; 32]).unwrap();
        let mut w = vec![0.; 64];
        w[0] = 1.;
        w[1] = 1. / 256.;
        w[32] = 1.;
        w[33] = 3. / 256.;
        assert_eq!(mixed_dot(&src.borrow(), &w[..32]), 1. + 1. / 256.);
        let weights = Cpu.upload(w).unwrap();
        let out = Cpu.zeros(4).unwrap();
        MixedCpu.op(
            Op::Linear {
                rows: 1,
                inner: 32,
                cols: 2,
                offset: 1,
            },
            &[&out, &src, &weights],
        );
        let snapshot = Cpu.zeros(2).unwrap();
        MixedCpu.op(
            Op::Copy {
                offset: 1,
                count: 2,
            },
            &[&snapshot, &out],
        );
        assert_eq!(snapshot.read(0..2), [1., 1. + 1. / 64.]);
        assert_eq!(out.read(0..4), [0., 1., 1. + 1. / 64., 0.]);
    }

    #[test]
    fn rms_reduction_matches_arm64_reference() {
        // Nonuniform magnitudes separate the reference tree from a left
        // fold and a single FP64 sum, even though every input fits BF16.
        for (n, expected) in [(128, 0x4ced_b7bc), (1536, 0x4ebb_310e)] {
            let x: Vec<_> = (0..n)
                .map(|j| ((j * 47) % 251 - 125) as f32 * 2f32.powi((j * 3) % 7 - 1))
                .collect();
            assert_eq!(mixed_squares(&x).to_bits(), expected);
        }
    }

    #[test]
    fn softmax_exponential_range_and_tail() {
        assert_eq!(attention_exp(0.), 1.);
        assert_eq!(attention_exp(f32::NEG_INFINITY), 0.);
        for i in 0..=9000 {
            let x = -(i as f32) / 100.;
            assert!(attention_exp(x).to_bits().abs_diff(x.exp().to_bits()) <= 3);
        }
    }

    #[test]
    fn mixed_attention_does_not_read_future_keys() {
        let rows = 15;
        let q = vec![0.5; rows * 2048];
        let mut k = vec![0.25; rows * 256];
        let mut v = vec![1.; rows * 256];
        let mut expected = vec![0.; rows * 2048];
        attention::<true>(&mut expected, &q, &k, &v, rows, 0);
        let mut actual = vec![0.; rows * 2048];
        k[13 * 256..].fill(-0.25);
        v[13 * 256..].fill(-10.);
        // Match the last key's score so the altered values affect the final row.
        k[14 * 256..].fill(0.25);
        attention::<true>(&mut actual, &q, &k, &v, rows, 0);
        assert_eq!(actual[..13 * 2048], expected[..13 * 2048]);
        assert_ne!(actual[14 * 2048], expected[14 * 2048]);
    }

    #[test]
    fn mixed_attention_keeps_the_prefix_causal() {
        let mut q = vec![0.; 2 * 2048];
        q[2048] = 1.;
        let mut k = vec![0.; 2 * 256];
        k[256] = 1.;
        let mut v = vec![0.; 2 * 256];
        v[..128].fill(1.);
        v[256..384].fill(-1.);
        let mut result = vec![0.; 4096];
        attention::<true>(&mut result, &q, &k, &v, 2, 0);
        let e = (-1. / 128f32.sqrt()).exp();
        let expected = cast::<true>((cast::<true>(e) - 1.) / (e + 1.));
        assert_ne!(expected, cast::<true>((e - 1.) / (e + 1.)));
        assert_eq!(result[0], 1.);
        assert_eq!(result[2048], expected);
        assert_eq!(result[2048 + 1024], 0.);
    }

    #[test]
    fn strided_attention_is_causal_and_grouped() {
        let q = vec![0.; 2 * 2048];
        let k = vec![0.; 2 * 256];
        let mut v = vec![0.; 2 * 256];
        for (i, head) in v.chunks_mut(128).enumerate() {
            head.fill(i as f32);
        }
        let mut result = vec![0.; 4096];
        attention::<false>(&mut result, &q, &k, &v, 2, 0);
        for (i, head) in result.as_chunks::<1024>().0.iter().enumerate() {
            assert!(head.iter().all(|x| *x == (i / 2 + i % 2) as f32));
        }
        let mut token = vec![0.; 2048];
        attention::<false>(&mut token, &q, &k, &v, 1, 1);
        assert_eq!(&result[2048..], token);
    }
    #[test]
    fn rotary_split_halves_and_zero_norm() {
        let mut x = [0.; 128];
        let w = [1.; 128];
        let mut angles = [0.; 128];
        angles[64..].fill(1.);
        rotary::<false>(&mut x, &w, &angles);
        assert_eq!(x, [0.; 128]);
        x[0] = 1.;
        rotary::<false>(&mut x, &w, &angles);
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
        conv::<false>(&mut a, &mut mem, &weights, &[0.]);
        let mut hist = [0.; 4];
        for row in b.chunks_mut(1) {
            conv::<false>(row, &mut hist, &weights, &[0.]);
        }
        assert_eq!(a, b);
        assert_eq!(hist, [2., 3., 4., 5.]);
        let mut x = vec![1.; 6144];
        let mut state = vec![0.; 3072 * 64];
        scan::<false>(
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
