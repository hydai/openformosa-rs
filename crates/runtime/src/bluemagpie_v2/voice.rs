//! Frozen, description-free BlueMagpie V2 speaker prior.
use super::*;
use crate::bluemagpie_v2::voice_ops::{BLOCKS, STEPS, VoiceOp, WIDTH};
use crate::{
    TtsRng,
    bluemagpie::noise::{Noise, mps_v2},
};

pub struct VoiceOutput {
    pub embedding: Vec<f32>,
    /// In trace mode the initial state, 32 updated states and 32 velocities.
    pub path: Vec<f32>,
    pub timing: Timing,
    pub wall_ms: f64,
}

/// Independent from the renderer so small, sequential voice steps can
/// run on Accelerate while text, timing and acoustics use Metal 4.
pub struct VoicePrior {
    pub backend: String,
    inner: Backend,
}

// Keep GPU resources on the calling thread. Only an exclusive borrow of
// the CPU weights (which contain RefCells) may cross a scoped thread.
enum Backend {
    Cpu(Prior<Cpu>),
    #[cfg(target_os = "macos")]
    Metal(Prior<crate::ops::metal::Metal>),
}

struct Prior<E: Engine> {
    engine: E,
    weights: Table<E::Buffer>,
}

impl VoicePrior {
    pub fn cpu(dir: &Path) -> Result<Self> {
        Ok(Self {
            backend: "cpu".into(),
            inner: Backend::Cpu(Prior::load(Cpu, dir)?),
        })
    }
    #[cfg(target_os = "macos")]
    pub fn metal(dir: &Path) -> Result<Self> {
        let e = crate::ops::metal::Metal::voice()?;
        Ok(Self {
            backend: format!("metal:{}", e.name()),
            inner: Backend::Metal(Prior::load(e, dir)?),
        })
    }
    /// One random voice per utterance. Only the low 31 seed bits are used.
    pub fn sample_voice(&self, seed: u32, trace: bool) -> Result<VoiceOutput> {
        self.sample_with_rng(seed, trace, TtsRng::Cpu)
    }

    pub(crate) fn sample_with_rng(
        &self,
        seed: u32,
        trace: bool,
        rng: TtsRng,
    ) -> Result<VoiceOutput> {
        match &self.inner {
            Backend::Cpu(cpu) => cpu.sample_voice(seed, trace, rng),
            #[cfg(target_os = "macos")]
            Backend::Metal(metal) => {
                objc2::rc::autoreleasepool(|_| metal.sample_voice(seed, trace, rng))
            }
        }
    }

    pub(crate) fn spawn_cpu<'s, 'env>(
        &'s mut self,
        scope: &'s std::thread::Scope<'s, 'env>,
        seed: u32,
        rng: TtsRng,
    ) -> Result<std::thread::ScopedJoinHandle<'s, Result<VoiceOutput>>> {
        let cpu = match &mut self.inner {
            Backend::Cpu(cpu) => cpu,
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => anyhow::bail!("voice overlap requires the CPU prior"),
        };
        Ok(std::thread::Builder::new()
            .name("v2-voice".into())
            .spawn_scoped(scope, move || cpu.sample_voice(seed, false, rng))?)
    }
}

fn noise(seed: u32, rng: TtsRng) -> Result<[f32; WIDTH]> {
    let seed = seed & 0x7fff_ffff;
    let raw = match rng {
        TtsRng::Cpu => Noise::new(seed).normal::<WIDTH>(),
        TtsRng::Mps => {
            let mut x = [0.; WIDTH];
            mps_v2(u64::from(seed), &mut x)?;
            x
        }
    };
    Ok(raw.map(|v| v * 0.6))
}

fn normalize(x: &[f32]) -> Result<Vec<f32>> {
    let mut s = [0f32; 4];
    for (i, &v) in x.iter().enumerate() {
        s[i % 4] += v * v;
    }
    let norm = s.iter().sum::<f32>().sqrt();
    ensure!(norm.is_finite() && norm > 1e-12, "invalid voice norm");
    Ok(x.iter().map(|v| v / norm).collect())
}

impl<E: Engine> Prior<E> {
    fn load(engine: E, dir: &Path) -> Result<Self> {
        let pin: Value =
            serde_json::from_str(include_str!("../../../../references/bluemagpie-v2.json"))?;
        let export: Value = serde_json::from_str(include_str!(
            "../../../../references/bluemagpie-v2-voice.json"
        ))?;
        ensure!(
            pin["revision"] == export["revision"]
                && export["source"] == pin["files"]["voice_prior.pt"]["sha256"]
                && export["steps"] == STEPS
                && export["description"].is_null()
                && export["temperature"] == 0.6,
            "incompatible prior export"
        );
        let mut weights = Table::new();
        read_weights(dir, "voice.safetensors", &export["voice"], |name, data| {
            weights.insert(format!("voice.{name}"), engine.upload(data)?);
            Ok(())
        })?;
        Ok(Self { engine, weights })
    }

    fn sample_voice(&self, seed: u32, trace: bool, rng: TtsRng) -> Result<VoiceOutput> {
        let start = Instant::now();
        let schedule = self
            .weights
            .get("voice.schedule")
            .context("voice weights missing")?;
        let mut path = self.engine.zeros((2 * STEPS + 1) * WIDTH)?;
        path.write(&noise(seed, rng)?);
        let hidden = self.engine.zeros(D)?;
        let norm = self.engine.zeros(D)?;
        let wide = self.engine.zeros(2 * D)?;
        let cmd = self.engine.begin()?;
        let apply = |op: VoiceOp, dst: &E::Buffer, src: &E::Buffer, key: &str| {
            let w = &self.weights[&format!("voice.{key}.weight")];
            let b = &self.weights[&format!("voice.{key}.bias")];
            cmd.op(Op::Speech(SpeechOp::Voice(op)), &[dst, src, w, b, schedule]);
        };
        for step in 0..STEPS {
            apply(VoiceOp::Input(step), &hidden, &path, "inp");
            for layer in 0..BLOCKS {
                let prefix = format!("blocks.{layer}");
                apply(
                    VoiceOp::Norm(Some(step * BLOCKS + layer)),
                    &norm,
                    &hidden,
                    &format!("{prefix}.norm"),
                );
                apply(VoiceOp::Up, &wide, &norm, &format!("{prefix}.a"));
                apply(VoiceOp::Down, &hidden, &wide, &format!("{prefix}.b"));
            }
            apply(VoiceOp::Norm(None), &norm, &hidden, "out.0");
            apply(VoiceOp::Euler(step), &path, &norm, "out.1");
        }
        let timing = cmd.finish()?;
        let embedding = normalize(&path.read(STEPS * WIDTH..(STEPS + 1) * WIDTH))?;
        let path = if trace {
            path.read(0..(2 * STEPS + 1) * WIDTH)
        } else {
            Vec::new()
        };
        ensure!(
            path.iter().all(|v| v.is_finite()),
            "invalid prior trajectory"
        );
        Ok(VoiceOutput {
            embedding,
            path,
            timing,
            wall_ms: elapsed(start),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires Metal, no model files"]
    fn mps_rng_v2_speaker_and_temperature() -> Result<()> {
        use crate::bluemagpie::noise::fixtures;
        use crate::bluemagpie_v2::assembly::digest;
        for row in fixtures("v2", "speaker") {
            let mut x = [0.; WIDTH];
            mps_v2(row["seed"].as_u64().unwrap(), &mut x)?;
            assert_eq!(digest(&x), row["sha256"], "{row}");
        }
        for row in fixtures("v2", "scaled") {
            let seed = row["seed"].as_u64().unwrap() as u32;
            let x = noise(seed, TtsRng::Mps)?;
            assert_eq!(digest(&x), row["sha256"], "{row}");
            assert_eq!(x, noise(seed | (1 << 31), TtsRng::Mps)?);
        }
        Ok(())
    }

    #[test]
    fn voice_seed_and_norm_boundaries() {
        let noise = |seed| super::noise(seed, TtsRng::Cpu).unwrap();
        let x = noise(17);
        assert_eq!(x, noise((1 << 31) + 17));
        assert_ne!(x, noise(0));
        assert_eq!(noise(0x7fff_ffff), noise(u32::MAX));
        let y = normalize(&x).unwrap();
        assert!((y.iter().map(|v| v * v).sum::<f32>() - 1.).abs() < 1e-6);
        for v in [0., f32::NAN, f32::INFINITY] {
            assert!(normalize(&[v; WIDTH]).is_err());
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires the immutable V2 voice export and Metal"]
    fn voice_trajectory() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join(".local/magpie-v2-voice");
        let ref_doc: Value = serde_json::from_slice(&std::fs::read(
            root.join("tests/fixtures/bluemagpie/voice/reference.json"),
        )?)?;
        let cases = ref_doc["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 8);
        for prior in [VoicePrior::cpu(&dir)?, VoicePrior::metal(&dir)?] {
            for case in cases {
                let seed = case["seed"].as_i64().unwrap() as u32;
                let r = prior.sample_voice(seed, true)?;
                assert_eq!(r.timing.gpu_ms > 0., prior.backend != "cpu");
                assert_eq!(r.timing.tensor_dispatches, 0);
                assert_eq!(r.embedding.len(), WIDTH);
                assert_eq!(r.path.len(), WIDTH * (2 * STEPS + 1));
                for step in 0..STEPS {
                    for j in 0..WIDTH {
                        let i = step * WIDTH + j;
                        assert_eq!(
                            r.path[i + WIDTH],
                            r.path[i] + r.path[i + (STEPS + 1) * WIDTH] / (STEPS as f32)
                        );
                    }
                }
                let bytes: Vec<_> = r
                    .path
                    .iter()
                    .chain(&r.embedding)
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
                assert_eq!(
                    crate::sha256(&bytes),
                    case["sha256"],
                    "{} {seed}",
                    prior.backend
                );
                let simple = prior.sample_voice(seed, false)?;
                assert!(simple.path.is_empty());
                assert_eq!(simple.embedding, r.embedding);
            }
        }
        Ok(())
    }
}
