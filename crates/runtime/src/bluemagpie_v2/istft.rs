//! Semantic decoder head, centered-past overlap and normalization.
use anyhow::{Result, ensure};
const N: usize = 640;
const BINS: usize = 321;
const HOP: usize = 160;

#[cfg(target_os = "macos")]
fn inverse(spec: &[f32], out: &mut [f32]) -> Result<()> {
    unsafe extern "C" {
        fn openformosa_irfft640(spec: *const f32, rows: usize, out: *mut f32) -> i32;
    }
    let rows = out.len() / N;
    ensure!(spec.len() == rows * 2 * BINS, "bad inverse FFT sizes");
    // SAFETY: rows is bounded by the decoder frame limit. Each input row
    // has exactly 321 pairs, and the output has room for 640 samples per row.
    ensure!(
        unsafe { openformosa_irfft640(spec.as_ptr(), rows, out.as_mut_ptr()) } == 0,
        "inverse FFT failed"
    );
    Ok(())
}
#[cfg(not(target_os = "macos"))]
fn inverse(spec: &[f32], out: &mut [f32]) -> Result<()> {
    use rustfft::{FftPlanner, num_complex::Complex};
    let fft = FftPlanner::<f32>::new().plan_fft_inverse(N);
    let mut buf = vec![Complex::<f32>::default(); N];
    for (row, y) in spec.chunks_exact(BINS * 2).zip(out.chunks_exact_mut(N)) {
        for k in 0..BINS {
            buf[k] = Complex::new(row[k * 2], row[k * 2 + 1]);
        }
        for k in BINS..N {
            buf[k] = buf[N - k].conj();
        }
        fft.process(&mut buf);
        for (v, z) in y.iter_mut().zip(&buf) {
            *v = z.re / N as f32;
        }
    }
    Ok(())
}

pub(super) fn decode(head: &[f32], samples: usize) -> Result<Vec<f32>> {
    let count = head.len() / (2 * BINS);
    ensure!(
        count > 0 && count * BINS * 2 == head.len() && samples <= count * HOP,
        "invalid spectrogram"
    );
    let mut pairs = Vec::with_capacity(head.len());
    for frame in head.as_chunks::<{ BINS * 2 }>().0 {
        for (&log, &phase) in frame[..BINS].iter().zip(&frame[BINS..]) {
            let mag = log.min(8.).exp();
            let (s, c) = phase.sin_cos();
            pairs.extend([mag * c, mag * s]);
        }
    }
    let mut time = vec![0.; count * N];
    inverse(&pairs, &mut time)?;
    let window: Vec<_> = (0..N)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU / N as f32 * i as f32).cos())
        .collect();
    let mut y = vec![0.; (count - 1) * HOP + N];
    let mut energy = vec![0.; y.len()];
    for (r, frame) in time.as_chunks::<N>().0.iter().enumerate() {
        for j in 0..N {
            y[r * HOP + j] += window[j] * frame[j];
            energy[r * HOP + j] += window[j] * window[j];
        }
    }
    let start = N - HOP;
    for i in start..start + samples {
        y[i] /= energy[i].max(1e-5);
    }
    Ok(y[start..][..samples].to_vec())
}

#[test]
fn inverse_dc_and_centered_overlap() {
    let mut spec = vec![0.; BINS * 2];
    spec[0] = N as f32;
    let mut y = vec![0.; N];
    inverse(&spec, &mut y).unwrap();
    assert!(y.iter().all(|s| (*s - 1.).abs() < 1e-6));
    let mut head = vec![0.; 8 * BINS];
    for row in head.as_chunks_mut::<{ BINS * 2 }>().0 {
        row[..BINS].fill(-100.);
        row[0] = (N as f32).ln();
    }
    let pcm = decode(&head, HOP).unwrap();
    // Four periodic Hann windows sum to two and their squares sum to 1.5.
    assert!(pcm.iter().all(|s| (*s - 4. / 3.).abs() < 2e-5));
}
