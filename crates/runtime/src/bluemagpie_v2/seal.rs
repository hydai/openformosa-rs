//! BlueMagpie V2 AudioSeal. Batch one, channel-major SEANet, fixed 16-bit message.
use super::{MAX_FRAMES, Table, read_weights};
use crate::bluemagpie_v2::voice_ops::exp;
use crate::ops::cpu::{gemm, gemm_into};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde_json::Value;
use std::{path::Path, time::Instant};

#[path = "seal_profile.rs"]
mod profile;
use profile::measure;
pub use profile::{SealDetail, SealProfile, SealStage};

#[path = "seal_math.rs"]
mod math;
use math::{elu, tanh};

const H: usize = 512;
const G: usize = 4 * H;
const STRIDES: [usize; 4] = [2, 4, 5, 8];
/// This limit applies to the entire edited utterance.
pub const MAX_SEAL_SAMPLES: usize = MAX_FRAMES * 320;

pub struct AudioSeal {
    weights: Table<Vec<f32>>,
    pool: rayon::ThreadPool,
    // Allocate the second pool only when requested. Both reuse the same weights.
    wide: std::sync::OnceLock<std::result::Result<rayon::ThreadPool, rayon::ThreadPoolBuildError>>,
}

/// Size of the dedicated AudioSeal worker pool. Does not control BLAS threads.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(try_from = "u8")]
pub enum SealThreads {
    #[default]
    Four = 4,
    Eight = 8,
}
impl TryFrom<u8> for SealThreads {
    type Error = &'static str;
    fn try_from(n: u8) -> std::result::Result<Self, Self::Error> {
        match n {
            4 => Ok(Self::Four),
            8 => Ok(Self::Eight),
            _ => Err("seal_threads must be 4 or 8"),
        }
    }
}

fn activate(x: &mut [f32]) {
    x.par_chunks_mut(16384).for_each(|part| {
        for v in part {
            *v = elu(*v);
        }
    });
}

fn add(x: &mut [f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + exp(-x))
}

impl AudioSeal {
    /// Load immutable, hash-pinned weights. The payload is part of this export.
    pub fn cpu(dir: &Path) -> Result<Self> {
        let pin: Value =
            serde_json::from_str(include_str!("../../../../references/bluemagpie-v2.json"))?;
        let export: Value = serde_json::from_str(include_str!(
            "../../../../references/bluemagpie-v2-seal.json"
        ))?;
        ensure!(
            export["revision"] == pin["revision"]
                && export["source"] == pin["files"]["watermark/generator.pth"]["sha256"]
                && export["sample_rate"] == 16000
                && export["frame_size"] == 320
                && export["bits"]
                    == serde_json::json!(
                        (0..16).rev().map(|i| (0xb202 >> i) & 1).collect::<Vec<_>>()
                    ),
            "incompatible AudioSeal export"
        );
        let mut weights = Table::new();
        read_weights(dir, "seal.safetensors", &export["seal"], |name, data| {
            weights.insert(name.to_owned(), data);
            Ok(())
        })?;
        ensure!(weights.len() == 73, "incomplete AudioSeal weights");
        Ok(Self {
            weights,
            wide: Default::default(),
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(SealThreads::Four as usize)
                .build()?,
        })
    }

    fn workers(&self, threads: SealThreads) -> Result<&rayon::ThreadPool> {
        match threads {
            SealThreads::Four => Ok(&self.pool),
            SealThreads::Eight => self
                .wide
                .get_or_init(|| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads as usize)
                        .build()
                })
                .as_ref()
                .map_err(|e| anyhow::anyhow!("AudioSeal worker pool: {e}")),
        }
    }

    /// Finalize mono 16 kHz audio after all edits, before PCM quantization.
    pub fn apply(&self, samples: &[f32]) -> Result<Vec<f32>> {
        self.apply_with(samples, SealThreads::Four, false, None)
    }

    pub(crate) fn apply_with(
        &self,
        samples: &[f32],
        threads: SealThreads,
        fused: bool,
        profile: Option<&mut SealProfile>,
    ) -> Result<Vec<f32>> {
        ensure!(
            !fused || threads == SealThreads::Four,
            "fused residual needs four AudioSeal workers"
        );
        let marked = self.workers(threads)?.install(|| match profile {
            None => self.generate(samples, fused, |_, _| {}, None),
            Some(p) => {
                p.stages.reserve(35);
                let mut last = Instant::now();
                let mut detail = SealDetail::default();
                let y = self.generate(
                    samples,
                    fused,
                    |key, _| p.stage(key, &mut last),
                    Some(&mut detail),
                )?;
                p.stage("mix", &mut last);
                p.detail = detail;
                Ok(y)
            }
        })?;
        ensure!(marked != samples, "unchanged AudioSeal output");
        Ok(marked)
    }

    #[cfg(test)]
    fn run(
        &self,
        samples: &[f32],
        threads: SealThreads,
        fused: bool,
        trace: impl FnMut(&str, &[f32]) + Send,
    ) -> Result<Vec<f32>> {
        self.workers(threads)?
            .install(|| self.generate(samples, fused, trace, None))
    }

    fn generate(
        &self,
        samples: &[f32],
        fused: bool,
        mut trace: impl FnMut(&str, &[f32]),
        mut detail: Option<&mut SealDetail>,
    ) -> Result<Vec<f32>> {
        ensure!(
            (1..=MAX_SEAL_SAMPLES).contains(&samples.len())
                && samples.iter().all(|x| x.is_finite()),
            "invalid AudioSeal input"
        );
        let mut x = self.conv(samples, "enc.0", 1, 7, 1);
        trace("enc.0", &x);
        let mut c = 32;
        for (i, s) in STRIDES.iter().copied().enumerate() {
            let j = 3 * i + 1;
            self.residual(&mut x, &format!("enc.{j}"), c, fused, detail.as_deref_mut());
            trace(&format!("enc.{j}"), &x);
            activate(&mut x);
            trace(&format!("enc.{}", j + 1), &x);
            let key = format!("enc.{}", j + 2);
            x = self.conv(&x, &key, c, 2 * s, s);
            trace(&key, &x);
            c *= 2;
        }
        self.lstm(&mut x, "enc", detail.as_deref_mut());
        trace("enc.13", &x);
        activate(&mut x);
        trace("enc.14", &x);
        x = self.conv(&x, "enc.15", H, 7, 1);
        trace("enc.15", &x);
        let frames = x.len() / 128;
        for (ch, b) in x.chunks_exact_mut(frames).zip(&self.weights["message"]) {
            for v in ch {
                *v += b;
            }
        }
        trace("msg.0", &x);
        x = self.conv(&x, "dec.0", 128, 7, 1);
        trace("dec.0", &x);
        self.lstm(&mut x, "dec", detail.as_deref_mut());
        trace("dec.1", &x);
        for (i, s) in STRIDES.iter().rev().copied().enumerate() {
            let j = 3 * i + 2;
            activate(&mut x);
            trace(&format!("dec.{j}"), &x);
            let key = format!("dec.{}", j + 1);
            x = self.upsample(&x, &key, c, s);
            trace(&key, &x);
            c /= 2;
            let key = format!("dec.{}", j + 2);
            self.residual(&mut x, &key, c, fused, detail.as_deref_mut());
            trace(&key, &x);
        }
        activate(&mut x);
        trace("dec.14", &x);
        x = self.conv(&x, "dec.15", 32, 7, 1);
        trace("dec.15", &x);
        x.truncate(samples.len());
        ensure!(
            x.len() == samples.len()
                && x.iter().all(|v| v.is_finite())
                && x.iter().any(|&v| v != 0.),
            "invalid AudioSeal signal"
        );
        trace("signal", &x);
        for (v, s) in x.iter_mut().zip(samples) {
            *v = (*s + *v).clamp(-1., 1.);
        }
        Ok(x)
    }

    fn residual(
        &self,
        x: &mut [f32],
        key: &str,
        c: usize,
        fused: bool,
        mut d: Option<&mut SealDetail>,
    ) {
        let mut block = d.as_ref().map(|_| profile::Residual {
            channels: c,
            width: x.len() / c,
            ..Default::default()
        });
        let mut tmp;
        let input = if fused {
            &*x
        } else {
            tmp = measure(block.as_mut().map(|p| &mut p.copy_ms), || x.to_vec());
            measure(block.as_mut().map(|p| &mut p.input_elu_ms), || {
                activate(&mut tmp)
            });
            &tmp
        };
        let mut y = measure(d.as_deref_mut().map(|p| &mut p.residual_conv_ms), || {
            self.conv_inner(
                input,
                &format!("{key}.block.1"),
                [c, 3, 1],
                fused,
                block.as_mut().map(|p| &mut p.three),
            )
        });
        measure(block.as_mut().map(|p| &mut p.middle_elu_ms), || {
            activate(&mut y)
        });
        let out = measure(d.as_deref_mut().map(|p| &mut p.residual_conv_ms), || {
            self.conv_inner(
                &y,
                &format!("{key}.block.3"),
                [c / 2, 1, 1],
                false,
                block.as_mut().map(|p| &mut p.one),
            )
        });
        measure(block.as_mut().map(|p| &mut p.add_ms), || add(x, &out));
        if let (Some(p), Some(b)) = (d, block) {
            p.residual_elu_ms += b.input_elu_ms + b.middle_elu_ms;
            p.blocks.push(b);
        }
    }

    fn conv(&self, x: &[f32], key: &str, c: usize, k: usize, s: usize) -> Vec<f32> {
        self.conv_inner(x, key, [c, k, s], false, None)
    }

    // Keep output initialization and the BLAS reduction identical in all modes.
    fn conv_inner(
        &self,
        x: &[f32],
        key: &str,
        [c, k, s]: [usize; 3],
        fused: bool,
        mut stats: Option<&mut profile::Conv>,
    ) -> Vec<f32> {
        let w = &self.weights[&format!("{key}.weight")];
        let b = &self.weights[&format!("{key}.bias")];
        let t = (x.len() / c).div_ceil(s);
        let m = b.len();
        let mut y = measure(stats.as_deref_mut().map(|v| &mut v.bias_ms), || {
            let mut y = vec![0.; m * t];
            for (row, bias) in y.chunks_exact_mut(t).zip(b) {
                row.fill(*bias);
            }
            y
        });
        let cols;
        let mat = if fused {
            assert_eq!((k, s), (3, 1));
            cols = measure(stats.as_deref_mut().map(|v| &mut v.fused_ms), || {
                Self::activated_columns(x, c)
            });
            &cols
        } else if k == 1 {
            x
        } else {
            cols = measure(stats.as_deref_mut().map(|v| &mut v.columns_ms), || {
                Self::columns(x, c, k, s)
            });
            &cols
        };
        measure(stats.map(|v| &mut v.gemm_ms), || {
            gemm_into::<true, false>(&mut y, w, mat, [m, t, c * k], [c * k, t, t], false, 1.);
        });
        y
    }

    // Each channel owns three adjacent rows. Compute ELU just once and
    // leave the two outer padding values at positive zero, even for n=1.
    fn activated_columns(x: &[f32], c: usize) -> Vec<f32> {
        let n = x.len() / c;
        let mut v = vec![0.; 3 * x.len()];
        v.par_chunks_exact_mut(3 * n)
            .zip(x.par_chunks_exact(n))
            .for_each(|(cols, src)| {
                let (left, tail) = cols.split_at_mut(n);
                let (mid, right) = tail.split_at_mut(n);
                for (dst, &val) in mid.iter_mut().zip(src) {
                    *dst = elu(val);
                }
                left[1..].copy_from_slice(&mid[..n - 1]);
                right[..n - 1].copy_from_slice(&mid[1..]);
            });
        v
    }

    // Left padding takes the odd extra tap. The last frame gets zero fill.
    fn columns(x: &[f32], c: usize, k: usize, s: usize) -> Vec<f32> {
        let n = x.len() / c;
        let t = n.div_ceil(s);
        let left = (k - s).div_ceil(2);
        let mut v = vec![0.; c * k * t];
        v.par_chunks_exact_mut(t).enumerate().for_each(|(i, row)| {
            let ch = &x[(i / k) * n..(i / k + 1) * n];
            let tap = i % k;
            let start = left.saturating_sub(tap).div_ceil(s).min(t);
            let end = (n + left).saturating_sub(tap).div_ceil(s).min(t);
            if start >= end {
                return;
            }
            let offset = start * s + tap - left;
            if s == 1 {
                row[start..end].copy_from_slice(&ch[offset..offset + end - start]);
            } else {
                for (d, a) in row[start..end]
                    .iter_mut()
                    .zip(ch[offset..].iter().step_by(s))
                {
                    *d = *a;
                }
            }
        });
        v
    }

    fn upsample(&self, x: &[f32], key: &str, c: usize, s: usize) -> Vec<f32> {
        let w = &self.weights[&format!("{key}.weight")];
        let b = &self.weights[&format!("{key}.bias")];
        let n = x.len() / c;
        let m = b.len();
        let mut columns = vec![0.; m * 2 * s * n];
        // Preserve storage order for the single-frame GEMV reduction.
        gemm_into::<false, true>(
            &mut columns,
            w,
            x,
            [m * 2 * s, n, c],
            [m * 2 * s, n, n],
            false,
            1.,
        );
        let mut y = vec![0.; m * n * s];
        let left = s.div_ceil(2);
        y.par_chunks_exact_mut(n * s)
            .zip(columns.par_chunks_exact(n * 2 * s))
            .zip(b)
            .for_each(|((row, cols), bias)| {
                for (j, dst) in row.iter_mut().enumerate() {
                    let index = j + left;
                    let frame = index / s;
                    let offset = index % s * n;
                    let a = if frame < n { cols[offset + frame] } else { 0. };
                    let b = if frame > 0 {
                        cols[offset + s * n + frame - 1]
                    } else {
                        0.
                    };
                    *dst = (a + b) + bias;
                }
            });
        y
    }

    fn lstm(&self, x: &mut [f32], key: &str, mut d: Option<&mut SealDetail>) {
        let n = x.len() / H;
        let mut input = vec![0.; x.len()];
        for (i, v) in input.iter_mut().enumerate() {
            *v = x[i % H * n + i / H];
        }
        let mut gates = vec![0.; G * n];
        for layer in 0..2 {
            let weight = |name: &str| &self.weights[&format!("{key}.{name}_l{layer}")];
            let (wi, bi) = (weight("weight_ih"), weight("bias_ih"));
            let (wh, bh) = (weight("weight_hh"), weight("bias_hh"));
            // The permuted first input is non-contiguous except for a single frame.
            measure(d.as_deref_mut().map(|p| &mut p.lstm_input_ms), || {
                if layer == 0 && n > 1 {
                    gemm(&mut gates, &input, wi, [n, G, H], [H, H, G], true, 1.);
                    for row in gates.as_chunks_mut::<G>().0 {
                        add(row, bi);
                    }
                } else {
                    for row in gates.as_chunks_mut::<G>().0 {
                        row.copy_from_slice(bi);
                    }
                    gemm_into::<true, false>(
                        &mut gates,
                        &input,
                        wi,
                        [n, G, H],
                        [H, H, G],
                        true,
                        1.,
                    );
                }
            });
            let mut hidden = [0.; H];
            let mut cell = [0.; H];
            let mut step = [0.; G];
            for (row, dst) in gates
                .as_chunks::<G>()
                .0
                .iter()
                .zip(input.as_chunks_mut::<H>().0)
            {
                measure(d.as_deref_mut().map(|p| &mut p.lstm_hidden_ms), || {
                    gemm(&mut step, &hidden, wh, [1, G, H], [H, H, G], true, 1.)
                });
                measure(d.as_deref_mut().map(|p| &mut p.lstm_gates_ms), || {
                    add(&mut step, bh);
                    add(&mut step, row);
                    for j in 0..H {
                        cell[j] = sigmoid(step[j + H]) * cell[j]
                            + sigmoid(step[j]) * tanh(step[j + H * 2]);
                        hidden[j] = tanh(cell[j]) * sigmoid(step[j + H * 3]);
                    }
                    dst.copy_from_slice(&hidden);
                });
            }
        }
        for (i, v) in input.iter().enumerate() {
            x[i % H * n + i / H] += v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn odd_padding_and_overlap() {
        let model = AudioSeal {
            wide: Default::default(),
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
            weights: Table::from([
                ("c.weight".into(), vec![1.; 10]),
                ("c.bias".into(), vec![0.5]),
                ("u.weight".into(), (1..=10).map(|v| v as f32).collect()),
                ("u.bias".into(), vec![1.]),
            ]),
        };
        // Stride five -> left pad/trim 3 and right pad/trim 2, then round up.
        assert_eq!(model.conv(&[1.; 8], "c", 1, 10, 5), [7.5, 6.5]);
        assert_eq!(
            model.upsample(&[1., 2.], "u", 1, 5),
            [5., 6., 9., 12., 15., 18., 21., 13., 15., 17.]
        );
    }

    #[test]
    fn reject_invalid_audio_before_accessing_weights() {
        let m = AudioSeal {
            wide: Default::default(),
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
            weights: Table::new(),
        };
        for x in [
            &[][..],
            &[f32::NAN],
            &[f32::INFINITY],
            &[f32::NEG_INFINITY],
            &vec![0.; MAX_SEAL_SAMPLES + 1],
        ] {
            assert!(m.apply(x).is_err());
        }
    }

    #[test]
    fn activation_boundaries() {
        for x in [-100., -17., -8.5, -1., -0.5, -0., 0., 0.125, 1., 9., 88.] {
            assert!((tanh(x) - x.tanh()).abs() < 2e-7);
            assert!((sigmoid(x) - 1. / (1. + (-x).exp())).abs() < 2e-7);
            let expected = if x >= 0. { x } else { x.exp_m1() };
            assert!((elu(x) - expected).abs() < 2e-7);
        }
    }

    #[test]
    fn activated_columns_match_each_bit() {
        for n in [1, 2, 3, 319, 320, 641, 16385] {
            let mut x = [-0., 0., -100., -0.01, 0.125, -1.25, 7., -7., 1.]
                .into_iter()
                .cycle()
                .take(n * 5)
                .collect::<Vec<_>>();
            let got = AudioSeal::activated_columns(&x, 5);
            activate(&mut x);
            let expected = AudioSeal::columns(&x, 5, 3, 1);
            assert_eq!(got.len(), 15 * n);
            for (a, b) in got.iter().zip(expected) {
                assert_eq!(a.to_bits(), b.to_bits(), "width {n}");
            }
        }
    }

    // Diagnostic controls. The two extended signals are repeated input
    // samples, not newly synthesized speech or service-time benchmarks.
    #[test]
    #[ignore = "requires AudioSeal export and local V2 reference"]
    fn residual_costs() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model = AudioSeal::cpu(&root.join(".local/magpie-v2-seal"))?;
        let reference: Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/bluemagpie/seal/reference.json"
        ))?;
        let mut cases = Vec::new();
        for (name, frames) in [("plain", 93), ("mixed", 288), ("mixed", 602)] {
            let bytes = fs::read(root.join(format!(".local/magpie-seal/reference/{name}.input")))?;
            let expected = reference["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|x| x["name"] == name)
                .unwrap();
            assert_eq!(crate::sha256(&bytes), expected["input"]);
            let x = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .cycle()
                .take(frames * 320)
                .collect::<Vec<_>>();
            let y = model.apply(&x)?;
            let hash = crate::sha256(&y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            if name == "plain" {
                assert_eq!(hash, expected["output"]);
            }
            cases.push((frames, x, hash));
        }
        for round in 0..6 {
            for i in 0..3 {
                let (frames, x, expected) = &cases[(i + round) % 3];
                let mut p = SealProfile::default();
                let now = Instant::now();
                let y = model.apply_with(x, SealThreads::Four, false, Some(&mut p))?;
                let seal_ms = now.elapsed().as_secs_f64() * 1000.;
                p.finish(seal_ms);
                let hash =
                    crate::sha256(&y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
                assert_eq!(&hash, expected);
                let r = serde_json::json!({"round":round,"frames":frames,"sha256":hash,"seal_ms":seal_ms,"seal_profile":p});
                eprintln!("D90_COST {r}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires AudioSeal export and local V2 reference"]
    fn seal_layers() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = std::env::var_os("MAGPIE_SEAL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join(".local/magpie-seal/reference"));
        let model = AudioSeal::cpu(&root.join(".local/magpie-v2-seal"))?;
        let doc: Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/bluemagpie/seal/reference.json"
        ))?;
        let hash =
            |v: &[f32]| crate::sha256(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let cases = doc["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 17);
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let bytes = fs::read(dir.join(format!("{name}.input")))?;
            assert_eq!(crate::sha256(&bytes), case["input"]);
            let x = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect::<Vec<_>>();
            assert_eq!(x.len(), case["samples"].as_u64().unwrap() as usize);
            for (threads, fused) in [
                (SealThreads::Four, false),
                (SealThreads::Four, true),
                (SealThreads::Eight, false),
            ] {
                let mut seen = std::collections::BTreeSet::new();
                let y = model.run(&x, threads, fused, |key, data| {
                    assert!(seen.insert(key.to_string()));
                    let gold = if key == "signal" {
                        &case["signal"]
                    } else {
                        &case["layers"][key]
                    };
                    assert_eq!(hash(data), *gold, "{name} {key}");
                })?;
                assert_eq!(seen.len(), 34);
                assert_eq!(hash(&y), case["output"]);
                // The single saturated sample is unchanged after clamping.
                // Never return it to a caller as successfully marked speech.
                let mut p = SealProfile::default();
                let t = Instant::now();
                let result = model.apply_with(&x, threads, fused, Some(&mut p));
                p.finish(t.elapsed().as_secs_f64() * 1000.);
                assert_eq!(p.stages.len(), 35);
                assert_eq!(p.detail.blocks.len(), 8);
                for b in &p.detail.blocks {
                    if fused {
                        assert_eq!(
                            (b.copy_ms, b.input_elu_ms, b.three.columns_ms),
                            (0., 0., 0.)
                        );
                    } else {
                        assert_eq!(b.three.fused_ms, 0.);
                    }
                }
                assert_eq!(p.stages.last().unwrap().name, "mix");
                assert!(p.other_ms >= 0.);
                assert_eq!(
                    model.workers(threads)?.current_num_threads(),
                    threads as usize
                );
                if x == y {
                    assert_eq!(name, "edge-1");
                    assert!(result.is_err());
                    assert!(model.apply_with(&x, threads, fused, None).is_err());
                } else {
                    assert_eq!(hash(&result?), case["output"]);
                    assert_eq!(
                        hash(&model.apply_with(&x, threads, fused, None)?),
                        case["output"]
                    );
                }
                eprintln!("{name} {threads:?} fused={fused} OK");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires AudioSeal export and local V2 reference"]
    fn seal_profile() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = std::env::var_os("MAGPIE_SEAL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join(".local/magpie-seal/reference"));
        let mut model = AudioSeal::cpu(&root.join(".local/magpie-v2-seal"))?;
        let read = |name: &str| -> Result<Vec<f32>> {
            Ok(fs::read(dir.join(name))?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect())
        };
        let x = read("mixed.input")?;
        let expected = read("mixed.output")?;
        for threads in [1, 4] {
            model.pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?;
            let mut totals = std::collections::BTreeMap::<String, f64>::new();
            let mut sum = 0.;
            let trials = 10;
            for pass in 0..=trials {
                let start = std::time::Instant::now();
                let mut now = start;
                let y = model.run(&x, SealThreads::Four, false, |key, _| {
                    if pass > 0 {
                        *totals.entry(key.to_string()).or_default() +=
                            now.elapsed().as_secs_f64() * 1000.;
                    }
                    now = std::time::Instant::now();
                })?;
                if pass > 0 {
                    sum += start.elapsed().as_secs_f64() * 1000.;
                }
                assert_eq!(y, expected);
            }
            for (k, v) in totals {
                eprintln!("threads={threads} {k} mean_ms={:.3}", v / f64::from(trials));
            }
            eprintln!(
                "threads={threads} total mean_ms={:.3}",
                sum / f64::from(trials)
            );
        }
        Ok(())
    }
}
