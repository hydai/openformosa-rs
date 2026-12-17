use anyhow::{Result, ensure};
#[cfg(not(target_os = "macos"))]
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
#[cfg(not(target_os = "macos"))]
use std::sync::Arc;

pub const SAMPLE_RATE: usize = 16000;
pub const CHUNK: usize = 10240;
pub const MELS: usize = 128;
pub(super) const STEP: usize = 15360;
const WIN: usize = 600;
const HOP: usize = 240;
const RADIUS: usize = 16;

// 4 * (2560 ms left window + 640 ms chunk + 30 * 20 ms convolution)
// plus the upstream 1 s guard and one extra retained chunk.
pub(super) const KEEP: usize = 16200usize.div_ceil(640) + 1;
pub const CAPACITY: usize = (KEEP + 1) * CHUNK;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Frame {
    /// Exclusive end in samples at 24 kHz.
    pub end: usize,
    /// One-based chunk when every required filter tap is available.
    pub chunk: usize,
}

pub struct Features {
    pub samples_24k: usize,
    pub frames: Vec<Frame>,
    /// Row-major [frames.len(), 128], including one final partial window.
    pub mel: Vec<f32>,
}
impl Features {
    pub fn encoder_frames(&self) -> impl Iterator<Item = Frame> + '_ {
        self.frames.iter().step_by(2).copied()
    }
}

fn plan(n: usize, n_out: usize) -> Vec<Frame> {
    if n == 0 {
        return Vec::new();
    }
    let full = if n_out < WIN {
        0
    } else {
        1 + (n_out - WIN) / HOP
    };
    let done = n_out / STEP;
    (0..=full)
        .map(|i| {
            let start = i * HOP;
            let end = (start + WIN).min(n_out);
            let required = (end - 1) * 2 / 3 + RADIUS + 1;
            let available = (required * 3).div_ceil(2);
            let chunk = if end - start == WIN && required <= n && available <= done * STEP {
                available.div_ceil(STEP)
            } else {
                done + 1
            };
            Frame { end, chunk }
        })
        .collect()
}

// 16 -> 24 kHz has three fractional phases and consumes two samples per cycle.
// Compute coefficients in f64, then round once, like the reference polyphase kernel.
fn coefficients() -> [[f32; 32]; 3] {
    use std::f64::consts::PI;
    std::array::from_fn(|r| {
        let phase = (r as f64 * 2. / 3.).fract();
        let taps: [f64; 32] = std::array::from_fn(|i| {
            let d = phase + 15. - i as f64;
            let a = PI * 0.95 * d;
            let sinc = if a == 0. { 1. } else { a.sin() / a };
            0.95 * sinc * (0.5 + 0.5 * (PI * d / 16.).cos())
        });
        let total = taps.iter().sum::<f64>();
        taps.map(|x| (x / total) as f32)
    })
}

pub struct Frontend {
    taps: [[f32; 32]; 3],
    window: [f32; WIN],
    filters: Vec<Vec<(usize, f32)>>,
    #[cfg(not(target_os = "macos"))]
    fft: Arc<dyn Fft<f32>>,
}
impl Default for Frontend {
    fn default() -> Self {
        let max = (2595. * (1f64 + 12000. / 700.).log10()) as f32;
        let spacing = max / (MELS + 1) as f32;
        let points: [f32; MELS + 2] = std::array::from_fn(|i| {
            let m = if i < 65 {
                i as f32 * spacing
            } else {
                (-spacing).mul_add((MELS + 1 - i) as f32, max)
            };
            700. * (10f32.powf(m / 2595.) - 1.)
        });
        let filters = points
            .windows(3)
            .map(|band| {
                (0..=WIN / 2)
                    .filter_map(|j| {
                        let hz = j as f32 * 40.;
                        let gain = ((hz - band[0]) / (band[1] - band[0]))
                            .min((band[2] - hz) / (band[2] - band[1]));
                        (gain > 0.).then_some((j, gain))
                    })
                    .collect()
            })
            .collect();
        // At the noise floor, even a one-ULP cosine difference is amplified
        // by log and standardization. Pin torch.hann_window(600) exactly.
        let hann: &[u8; WIN * 4] = include_bytes!("../../../../references/flash-hann.f32le");
        let window = std::array::from_fn(|i| f32::from_le_bytes(hann.as_chunks::<4>().0[i]));
        Self::new(window, filters)
    }
}
impl Frontend {
    // Full BlackBear persists these buffers in the acoustic checkpoint. Its
    // training-time Hann window differs slightly from torch on this host.
    pub(crate) fn from_checkpoint(window: &[f32], bank: &[f32]) -> Result<Self> {
        ensure!(
            window.len() == WIN && bank.len() == (WIN / 2 + 1) * MELS,
            "invalid acoustic frontend shape"
        );
        ensure!(
            window.iter().chain(bank).all(|value| value.is_finite()),
            "non-finite acoustic frontend"
        );
        // Transpose the row-major [frequency, mel] weights into sparse bands.
        let mut filters = vec![Vec::new(); MELS];
        for (bin, gains) in bank.as_chunks::<MELS>().0.iter().enumerate() {
            for (band, &gain) in filters.iter_mut().zip(gains) {
                if gain != 0. {
                    band.push((bin, gain));
                }
            }
        }
        Ok(Self::new(window.try_into()?, filters))
    }

    fn new(window: [f32; WIN], filters: Vec<Vec<(usize, f32)>>) -> Self {
        Self {
            taps: coefficients(),
            window,
            filters,
            #[cfg(not(target_os = "macos"))]
            fft: FftPlanner::new().plan_fft_forward(WIN),
        }
    }

    pub(super) fn resample(&self, pcm: &[i16]) -> Vec<f32> {
        let mut padded = vec![0.; pcm.len() + 2 * RADIUS];
        for (dst, &value) in padded[RADIUS - 1..].iter_mut().zip(pcm) {
            *dst = value as f32 / 32768.;
        }
        (0..(pcm.len() * 3).div_ceil(2))
            .map(|t| {
                let start = t * 2 / 3;
                self.taps[t % 3]
                    .iter()
                    .zip(&padded[start..start + 32])
                    .fold(0f32, |acc, (w, x)| x.mul_add(*w, acc))
            })
            .collect()
    }

    #[cfg(target_os = "macos")]
    fn power(&self, wave: &[f32], rows: usize) -> Result<Vec<[f32; WIN / 2 + 1]>> {
        unsafe extern "C" {
            fn openformosa_rfft600(input: *const f32, rows: usize, power: *mut f32) -> i32;
        }
        const {
            assert!(WIN == 600);
        }
        let mut input = vec![[0.; WIN]; rows];
        for (row, frame) in input.iter_mut().zip(wave.windows(WIN).step_by(HOP)) {
            for i in 0..WIN {
                row[i] = frame[i] * self.window[i];
            }
        }
        let mut output = vec![[0.; WIN / 2 + 1]; rows];
        // SAFETY: disjoint contiguous buffers hold rows * 600 and rows * 301
        // f32 values. The synchronous C++ function never retains these pointers.
        let status =
            unsafe { openformosa_rfft600(input.as_ptr().cast(), rows, output.as_mut_ptr().cast()) };
        ensure!(status == 0, "Flash real FFT failed");
        Ok(output)
    }

    #[cfg(not(target_os = "macos"))]
    fn power(&self, wave: &[f32], rows: usize) -> Result<Vec<[f32; WIN / 2 + 1]>> {
        let mut output = vec![[0.; WIN / 2 + 1]; rows];
        let mut spectrum = [Complex32::default(); WIN];
        let mut scratch = vec![Complex32::default(); self.fft.get_inplace_scratch_len()];
        for (t, power) in output.iter_mut().enumerate() {
            for (i, v) in spectrum.iter_mut().enumerate() {
                *v = Complex32::new(wave[t * HOP + i] * self.window[i], 0.);
            }
            self.fft.process_with_scratch(&mut spectrum, &mut scratch);
            for (p, v) in power.iter_mut().zip(&spectrum) {
                *p = v.norm_sqr();
            }
        }
        Ok(output)
    }

    /// Process one bounded history window. For longer inputs use the streaming session.
    pub fn extract(&self, pcm: &[i16]) -> Result<Features> {
        ensure!(
            pcm.len() <= CAPACITY,
            "window exceeds {CAPACITY} PCM samples, use streaming"
        );
        self.extract_window(pcm)
    }

    // The full model has a separate single-pass limit. Callers must bound the PCM first.
    pub(crate) fn extract_window(&self, pcm: &[i16]) -> Result<Features> {
        let mut wave = self.resample(pcm);
        let samples_24k = wave.len();
        let frames = plan(pcm.len(), samples_24k);
        let mut mel = vec![0.; frames.len() * MELS];
        wave.resize(samples_24k + WIN, 0.);
        let powers = self.power(&wave, frames.len())?;
        for (row, power) in mel.as_chunks_mut::<MELS>().0.iter_mut().zip(&powers) {
            for (value, band) in row.iter_mut().zip(&self.filters) {
                let energy = band
                    .iter()
                    .fold(0f32, |sum, &(j, g)| power[j].mul_add(g, sum));
                *value = energy.max(1e-10).ln();
            }
            let mean = (row.iter().map(|&v| v as f64).sum::<f64>() / MELS as f64) as f32;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / MELS as f32;
            let std = var.sqrt().max(1e-5);
            for v in row {
                *v = (*v - mean) / std;
            }
        }
        Ok(Features {
            samples_24k,
            frames,
            mel,
        })
    }
}

#[test]
fn checkpoint_frontend_uses_saved_window_and_frequency_axis() -> Result<()> {
    let mut window = [0.; WIN];
    window[3] = 0.125;
    let mut bank = vec![0.; (WIN / 2 + 1) * MELS];
    bank[17 * MELS + 4] = 0.75;
    let front = Frontend::from_checkpoint(&window, &bank)?;
    assert_eq!(front.window, window);
    assert_eq!(front.filters[4], [(17, 0.75)]);
    assert!(front.filters[17].is_empty());
    assert!(Frontend::from_checkpoint(&window[..WIN - 1], &bank).is_err());
    assert!(Frontend::from_checkpoint(&window, &bank[1..]).is_err());
    bank[0] = f32::NAN;
    assert!(Frontend::from_checkpoint(&window, &bank).is_err());
    Ok(())
}
