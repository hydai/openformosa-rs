//! Construct the released FP32 flow inputs directly from the score.
//! Previously generated frames participate in the random draw but have zero
//! tail weight. The fresh score alone determines the next chunk's prefix.
use super::{Assembly, Conditions, MAX_FRAMES, PREFIX, Rendered, Renderer, Timing, WIDTH, digest};
use crate::{
    TtsRng,
    bluemagpie::noise::{Noise, mps_v2},
    bluemagpie_v2::acoustic::{ScoreInput, Unit},
};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::time::Instant;

const SILENCE: usize = 1;
const FEATURES: usize = 768;

/// Fixed settings and per-utterance state. The CPU generator consumes the
/// low 32 bits of the acoustic seed, independently of the speaker prior.
pub struct Sampling {
    seed: u64,
    rng: TtsRng,
    steps: usize,
    cfg: f64,
    tail: bool,
    hard: Vec<f32>,
    context: Vec<f32>,
}

impl Sampling {
    pub fn new(seed: u32, steps: usize, cfg: f64, tail: bool) -> Result<Self> {
        Self::with_rng(u64::from(seed), TtsRng::Cpu, steps, cfg, tail)
    }

    pub(crate) fn with_rng(
        seed: u64,
        rng: TtsRng,
        steps: usize,
        cfg: f64,
        tail: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=32).contains(&steps) && (cfg as f32).is_finite(),
            "invalid V2 sampling parameters"
        );
        Ok(Self {
            seed,
            rng,
            steps,
            cfg,
            tail,
            hard: vec![],
            context: vec![],
        })
    }

    fn draw(&self, index: usize, units: &[Unit], prefix: usize, ticks: usize) -> Result<Draw> {
        ensure!(
            prefix <= PREFIX
                && prefix.is_multiple_of(2)
                && (2..=MAX_FRAMES * 2).contains(&ticks)
                && ticks.is_multiple_of(2)
                && prefix + ticks / 2 <= MAX_FRAMES
                && (1..=ticks).contains(&units.len())
                && units.iter().all(|u| (1..=ticks).contains(&u.ticks))
                && units.iter().map(|u| u.ticks).sum::<usize>() == ticks,
            "invalid V2 sampling timeline"
        );
        let frames = prefix + ticks / 2;
        let seed = self.seed.wrapping_add((index as u64).wrapping_mul(7919));
        let (seed, noise) = match self.rng {
            TtsRng::Cpu => {
                let mut rng = Noise::new(seed as u32);
                let mut noise = Vec::with_capacity(frames * WIDTH);
                for _ in 0..frames {
                    noise.extend(rng.normal::<WIDTH>());
                }
                (u64::from(seed as u32), noise)
            }
            TtsRng::Mps => {
                // One randn([1,T,32]) call, including the previous chunk's prefix.
                let mut noise = vec![0.; frames * WIDTH];
                mps_v2(seed, &mut noise)?;
                (seed, noise)
            }
        };
        let mut weights = vec![0.; frames];
        if self.tail {
            tail_weights(units, &mut weights[prefix..]);
        }
        let cfg = self.cfg as f32;
        let mut scale = vec![cfg; frames];
        if self.tail && self.cfg > 1. {
            // The upstream scalar difference is computed before conversion
            // to FP32. Torch performs multiply and add as separate operations.
            let delta = (1. - self.cfg) as f32;
            for (g, w) in scale.iter_mut().zip(&weights) {
                *g += delta * w;
            }
        }
        Ok(Draw {
            seed,
            noise,
            weights,
            scale,
        })
    }
}

struct Draw {
    seed: u64,
    noise: Vec<f32>,
    weights: Vec<f32>,
    scale: Vec<f32>,
}

fn tail_weights(units: &[Unit], out: &mut [f32]) {
    let mut mask = vec![0u8; out.len() * 2];
    let len = mask.len();
    let mut end = 0;
    for (i, u) in units.iter().enumerate() {
        end += u.ticks;
        if u.phone == SILENCE {
            continue;
        }
        if let Some(next) = units.get(i + 1)
            && (next.phone != SILENCE || (i + 2 < units.len() && next.ticks < 12))
        {
            continue;
        }
        mask[end.saturating_sub(20)..len.min(end + 10)].fill(1);
    }
    // Four-tick moving average with replicated edges, then average pairs
    // of ticks. NumPy's even 'same' filter starts two ticks to the left.
    let at = |i: usize| mask[i.min(len - 1)];
    for (i, x) in out.iter_mut().enumerate() {
        let t = i * 2;
        let count = at(t.saturating_sub(2))
            + 2 * at(t.saturating_sub(1))
            + 2 * at(t)
            + 2 * at(t + 1)
            + at(t + 2);
        *x = f32::from(count) * 0.125;
    }
}

/// SHA-256 of the same FP32 arrays the reference passes to the flow.
#[derive(Serialize)]
pub struct SamplingTrace {
    pub frames: usize,
    pub prefix: usize,
    seed: u64,
    tail: bool,
    noise: String,
    weights: String,
    scale: String,
    hard: String,
    context: String,
    known: String,
    global_pair: String,
}

pub struct Sampled {
    pub rendered: Rendered,
    pub trace: SamplingTrace,
    pub score_timing: Timing,
    pub score_ms: f64,
    pub sample_ms: f64,
}

impl Assembly {
    pub fn sampled(
        starts: &[Option<f64>],
        duration: Option<f64>,
        continuity: bool,
        settings: Sampling,
    ) -> Result<Self> {
        let mut a = Self::new(starts, duration, continuity)?;
        a.sampling = Some(settings);
        Ok(a)
    }

    pub fn uses_sampling(&self) -> bool {
        self.sampling.is_some()
    }

    pub fn render_units(&mut self, model: &Renderer, input: &ScoreInput<'_>) -> Result<Sampled> {
        let span = self
            .pending
            .ok_or_else(|| anyhow::anyhow!("missing V2 chunk plan"))?;
        let settings = self
            .sampling
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing V2 sampling settings"))?;
        let prefix = self.tail.len() / WIDTH;
        let start = Instant::now();
        let draw = settings.draw(self.index, input.units, prefix, span.ticks)?;
        let prep = start.elapsed();
        let score = model.score(input, false)?;
        let start = Instant::now();
        let hard = [settings.hard.as_slice(), score.hard.as_slice()].concat();
        let context = [settings.context.as_slice(), score.context.as_slice()].concat();
        let frames = draw.scale.len();
        let mut known = vec![0.; frames * WIDTH];
        known[..self.tail.len()].copy_from_slice(&self.tail);
        let trace = SamplingTrace {
            frames,
            prefix,
            seed: draw.seed,
            tail: settings.tail,
            noise: digest(&draw.noise),
            weights: digest(&draw.weights),
            scale: digest(&draw.scale),
            hard: digest(&hard),
            context: digest(&context),
            known: digest(&known),
            global_pair: digest(&score.global_pair),
        };
        let c = Conditions {
            hard: &hard,
            context: &context,
            global_pair: &score.global_pair,
            known: &known,
            scale: &draw.scale,
            noise: &draw.noise,
            steps: settings.steps,
        };
        let prep = prep + start.elapsed();
        let rendered = self.render_conditions(model, &c)?;
        let start = Instant::now();
        let keep = self.tail.len() / WIDTH * FEATURES;
        let settings = self.sampling.as_mut().expect("sampled assembly");
        settings.hard.clear();
        settings.context.clear();
        settings
            .hard
            .extend_from_slice(&score.hard[score.hard.len() - keep..]);
        settings
            .context
            .extend_from_slice(&score.context[score.context.len() - keep..]);
        Ok(Sampled {
            rendered,
            trace,
            score_timing: score.timing,
            score_ms: score.wall_ms,
            sample_ms: (prep + start.elapsed()).as_secs_f64() * 1000.,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn units(ticks: &[i32]) -> Vec<Unit> {
        ticks
            .iter()
            .map(|&n| Unit {
                phone: if n < 0 { SILENCE } else { 2 },
                ticks: n.unsigned_abs() as usize,
                language: 1,
                stress: 0,
            })
            .collect()
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires Metal, no model files"]
    fn mps_rng_v2_flow_full_seed_and_prefix() -> Result<()> {
        for row in crate::bluemagpie::noise::fixtures("v2", "flow") {
            let seed = row["seed"].as_i64().unwrap() as u64;
            let frames = row["count"].as_u64().unwrap() as usize / WIDTH;
            let (initial, index, prefix) = if seed == u64::from(u32::MAX) + 7919 {
                (u64::from(u32::MAX), 1, 2)
            } else {
                (seed, 0, 0)
            };
            let s = Sampling::with_rng(initial, TtsRng::Mps, 8, 2.5, true)?;
            let ticks = (frames - prefix) * 2;
            let draw = s.draw(index, &units(&[ticks as i32]), prefix, ticks)?;
            assert_eq!(draw.seed, seed);
            assert_eq!(digest(&draw.noise), row["sha256"], "{row}");
        }
        Ok(())
    }

    #[test]
    fn boundaries_and_guidance() -> Result<()> {
        let s = Sampling::new(u32::MAX, 8, 2.5, true)?;
        let fresh = units(&[30, -12, 38, -20]);
        let a = s.draw(1, &fresh, 2, 100)?;
        assert_eq!(a.seed, 7918);
        assert_eq!(a.noise.len(), 52 * WIDTH);
        assert_eq!(&a.scale[..2], &[2.5, 2.5]);
        assert_eq!(a.weights[2 + 10], 1.);
        assert_eq!(a.scale[2 + 10], 1.);
        assert_eq!(a.weights[2 + 49], 0.);
        assert_eq!(
            s.draw(1, &units(&[30, -11, 39, -20]), 2, 100)?.weights[2 + 10],
            0.
        );
        let b = Sampling::new(7918, 8, 0.75, true)?.draw(0, &fresh, 2, 100)?;
        assert_eq!(b.noise, a.noise);
        assert_eq!(b.weights, a.weights);
        assert!(b.scale.iter().all(|&g| g == 0.75));
        let c = Sampling::new(7918, 8, 2.5, false)?.draw(0, &fresh, 2, 100)?;
        assert!(c.weights.iter().all(|&w| w == 0.));
        assert!(c.scale.iter().all(|&g| g == 2.5));
        Ok(())
    }

    #[test]
    fn invalid_parameters_and_lengths() -> Result<()> {
        for (steps, cfg) in [
            (0, 1.),
            (33, 2.),
            (1, f64::NAN),
            (1, f64::INFINITY),
            (1, f64::MAX),
        ] {
            assert!(Sampling::new(0, steps, cfg, true).is_err());
        }
        let s = Sampling::new(0, 1, 1., true)?;
        for (n, k, t) in [
            (2, 1, 2),
            (2, 152, 2),
            (2, 0, 4),
            (0, 0, 0),
            (3, 0, 3),
            (2048, 2, 2048),
        ] {
            assert!(s.draw(0, &units(&[n]), k, t).is_err());
        }
        assert!(s.draw(0, &units(&[0, 2]), 0, 2).is_err());
        assert!(s.draw(0, &[], 0, 2).is_err());
        Ok(())
    }

    // These probes contain hashes and signed durations only. No model or
    // private speech files are needed to run the Apple FP32 comparison.
    #[cfg(target_os = "macos")]
    #[test]
    fn sampling_reference() -> Result<()> {
        use serde_json::Value;
        let doc: Value = serde_json::from_str(include_str!(
            "../../../../../tests/fixtures/bluemagpie/sampling/reference.json"
        ))?;
        let mut count = 0;
        let mut check = |name: &str, index: usize, cfg: f64, seed: u32, e: &Value| -> Result<()> {
            let ticks: Vec<i32> = serde_json::from_value(e["ticks"].clone())?;
            let k = e["prefix"].as_u64().or_else(|| e["skip"].as_u64()).unwrap() as usize;
            let tail = e["tail"].as_bool().unwrap_or(true);
            let s = Sampling::new(seed, 8, cfg, tail)?;
            let draw = s.draw(
                index,
                &units(&ticks),
                k,
                ticks.iter().map(|x| x.unsigned_abs() as usize).sum(),
            )?;
            assert_eq!(e["frames"], draw.weights.len());
            for (key, data) in [
                ("weights", draw.weights),
                ("scale", draw.scale),
                ("noise", draw.noise),
            ] {
                assert_eq!(e[key], digest(&data), "{name}-{index} {key}");
            }
            count += 1;
            Ok(())
        };
        let seed = |v: &Value| {
            v.as_u64()
                .map(|x| x as u32)
                .unwrap_or_else(|| v.as_i64().unwrap() as u32)
        };
        for r in doc["probes"].as_array().unwrap() {
            check(
                r["name"].as_str().unwrap(),
                0,
                r["cfg"].as_f64().unwrap(),
                seed(&r["seed"]),
                r,
            )?;
        }
        for r in doc["cases"].as_array().unwrap() {
            for (i, e) in r["sampling"].as_array().unwrap().iter().enumerate() {
                check(
                    r["name"].as_str().unwrap(),
                    i,
                    r["cfg"].as_f64().unwrap(),
                    seed(&r["seed"]),
                    e,
                )?;
            }
        }
        assert_eq!(count, 38);
        println!("{count} pinned sampling traces OK");
        Ok(())
    }
}
