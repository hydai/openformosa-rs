//! BlueMagpie V1. Offline, mono batch-one synthesis with a verified FP32 export.
mod acoustic;
mod mini;
pub(crate) mod noise;
pub(crate) mod ops;
#[cfg(test)]
mod tests;
mod text;
mod vae;
mod weights;
use crate::{
    HIDDEN, Timing, TtsRng,
    graph::{Graph, Input, Network},
    ops::Engine,
};
use acoustic::{Schedule, Voice};
use anyhow::{Result, ensure};
use mini::{Bank, Kind};
use serde::Serialize;
use std::{collections::HashMap, time::Instant};
pub use text::normalize;
use tokenizers::Tokenizer;
use weights::Table;
pub use weights::{EXPORT, Snapshot, research_speaker_b};
pub const SAMPLE_RATE: u32 = 48000;
pub const SAMPLES_PER_PATCH: usize = 7680;

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub seed: u32,
    pub rng: TtsRng,
    pub steps: usize,
    pub cfg: f32,
    pub max_patches: usize,
    pub max_chars: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            seed: 314159,
            rng: TtsRng::Cpu,
            steps: 10,
            cfg: 2.,
            max_patches: 160,
            max_chars: 80,
        }
    }
}
impl Options {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (2..=32).contains(&self.steps) && (0.0..=5.).contains(&self.cfg),
            "steps must be 2..32 and CFG must be 0..5"
        );
        ensure!(
            (1..=256).contains(&self.max_patches) && (1..=256).contains(&self.max_chars),
            "patch and character limits must be 1..256"
        );
        Ok(())
    }
    pub fn chunks(&self, s: &str) -> Result<Vec<String>> {
        self.validate()?;
        ensure!(s.chars().count() <= 4096, "input exceeds 4096 characters");
        let normalized = normalize(s);
        ensure!(!normalized.is_empty(), "no text after normalization");
        let parts = text::split(&normalized, self.max_chars);
        ensure!(
            (1..=64).contains(&parts.len()),
            "expected 1..64 speech chunks"
        );
        Ok(parts)
    }
}
#[derive(Serialize)]
pub struct Metrics {
    pub tokens: usize,
    pub patches: usize,
    pub reason: &'static str,
    pub stop_probabilities: Vec<f32>,
    pub semantic: Timing,
    pub acoustic: Timing,
    pub flow: Timing,
    pub flow_ms: f64,
    pub flow_small_dispatches: usize,
    pub first_patch_ms: f64,
    pub vae_ms: f64,
    pub wall_ms: f64,
    pub samples: usize,
    pub pause_samples: usize,
}
pub struct Speech {
    pub audio: Vec<f32>,
    pub chunks: Vec<Metrics>,
    pub wall_ms: f64,
    #[cfg(test)]
    trace: HashMap<&'static str, Vec<f32>>,
}
pub struct Model {
    pub backend: String,
    pub fallback: Option<String>,
    pub tensor_ops: bool,
    pub small_dit: bool,
    inner: Box<dyn Synthesize>,
}
trait Synthesize {
    fn speak(
        &self,
        parts: &[String],
        voice: Option<&[f32; 192]>,
        options: Options,
        #[cfg(test)] history: Option<&[f32]>,
    ) -> Result<Speech>;
}
struct Native<E: Engine> {
    tokens: Tokenizer,
    semantic: Graph<E>,
    bank: Bank<E>,
    w: Table,
    vae: vae::Decoder,
}

impl Model {
    pub fn cpu(s: Snapshot) -> Result<Self> {
        let inner = Native::new(s, crate::ops::cpu::Cpu, crate::ops::cpu::Cpu)?;
        Ok(Self {
            backend: "cpu".into(),
            fallback: None,
            tensor_ops: false,
            small_dit: false,
            inner: Box::new(inner),
        })
    }
    /// Preserve the original general-purpose Metal and TensorOps paths.
    pub fn metal(s: Snapshot, auto: bool, tensor_ops: bool) -> Result<Self> {
        Self::load_gpu(s, Some((tensor_ops, false)), auto)
    }

    /// Require Metal 4 and the 16x32 DiT projection kernel.
    pub fn metal_tiled(s: Snapshot) -> Result<Self> {
        Self::load_gpu(s, Some((true, true)), false)
    }

    /// Prefer the small DiT kernel, then ordinary Metal, then CPU.
    pub fn auto(s: Snapshot) -> Result<Self> {
        Self::load_gpu(s, None, true)
    }

    fn load_gpu(s: Snapshot, requested: Option<(bool, bool)>, allow_cpu: bool) -> Result<Self> {
        #[cfg(target_os = "macos")]
        let fallback = {
            use crate::ops::metal::Metal;
            let prepare = |tensor, small| -> Result<_> {
                let base = Metal::magpie(tensor, false)?;
                let acoustic = Metal::magpie(tensor, small)?;
                Ok((base, acoustic, tensor, small))
            };
            let (pipelines, reason) = match requested {
                None => crate::ops::prefer_tensor(|tensor| prepare(tensor, tensor)),
                Some((tensor, small)) => match prepare(tensor, small) {
                    Ok(pair) => (Some(pair), None),
                    Err(e) if allow_cpu => (None, Some(e.to_string())),
                    Err(e) => return Err(e),
                },
            };
            if let Some((base, acoustic, tensor_ops, small_dit)) = pipelines {
                return Ok(Self {
                    backend: format!("metal:{}", base.name()),
                    fallback: reason,
                    tensor_ops,
                    small_dit,
                    inner: Box::new(Native::new(s, base, acoustic)?),
                });
            }
            reason
        };
        #[cfg(not(target_os = "macos"))]
        let fallback = {
            let _ = requested;
            ensure!(allow_cpu, "Metal requires macOS");
            Some("Metal requires macOS".into())
        };
        let mut model = Self::cpu(s)?;
        model.fallback = fallback;
        Ok(model)
    }
    /// No speaker vector uses the checkpoint's learned null token.
    pub fn speak(&self, s: &str, voice: Option<&[f32; 192]>, options: Options) -> Result<Speech> {
        let parts = options.chunks(s)?;
        ensure!(
            voice.is_none_or(|v| v.iter().all(|n| n.is_finite())),
            "nonfinite speaker"
        );
        self.inner.speak(
            &parts,
            voice,
            options,
            #[cfg(test)]
            None,
        )
    }
}
fn add_time(dst: &mut Timing, t: Timing) {
    dst.encode_ms += t.encode_ms;
    dst.wait_ms += t.wait_ms;
    dst.gpu_ms += t.gpu_ms;
    dst.tensor_dispatches += t.tensor_dispatches;
    dst.flow_small_dispatches += t.flow_small_dispatches;
    dst.split_attention_calls += t.split_attention_calls;
}
fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

impl<E: Engine> Native<E> {
    fn new(s: Snapshot, base: E, engine: E) -> Result<Self> {
        let mut semantic = HashMap::new();
        let mut w = Table::new();
        let mut weights = HashMap::new();
        let mut codec = Table::new();
        for (name, values) in s.weights() {
            if name == "base_lm.backbone.embed_tokens.weight" {
                w.insert("embed".into(), values);
            } else if let Some(key) = name.strip_prefix("base_lm.backbone.") {
                semantic.insert(format!("model.{key}"), base.upload(values)?);
            } else if name.starts_with("feat_encoder.encoder.")
                || name.starts_with("feat_decoder.estimator.decoder.")
                || name.starts_with("residual_lm.")
            {
                weights.insert(name.to_owned(), engine.upload(values)?);
            } else if let Some(key) = name.strip_prefix("vae.") {
                codec.insert(key.to_owned(), values);
            } else {
                w.insert(name.to_owned(), values);
            }
        }
        ensure!(
            semantic.len() == 379 && weights.len() == 291,
            "unexpected V1 layer inventory"
        );
        let vae = vae::Decoder::new(codec)?;
        Ok(Self {
            tokens: s.tokenizer,
            semantic: Graph::semantic(base, semantic),
            bank: Bank {
                engine,
                weights,
                factors: s.factors,
            },
            w,
            vae,
        })
    }

    fn chunk(
        &self,
        s: &str,
        voice: &Voice,
        options: Options,
        schedule: &Schedule,
        out: &mut Speech,
        #[cfg(test)] history: Option<&[f32]>,
    ) -> Result<()> {
        let t = Instant::now();
        let w = &self.w;
        let ids = self
            .tokens
            .encode(s, false)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
        let ids = ids.get_ids();
        let n = ids.len() + 2;
        let capacity = n + options.max_patches;
        ensure!(
            n > 2 && capacity <= 8192,
            "empty tokens or V1 context exceeded"
        );
        let mut prompt = voice
            .slot
            .clone()
            .unwrap_or_else(|| w["embed"][114826 * HIDDEN..][..HIDDEN].to_vec());
        for &id in ids.iter().chain([&114822]) {
            prompt.extend_from_slice(&w["embed"][id as usize * HIDDEN..][..HIDDEN]);
        }
        // Reserve the full prefill tile even for a short text and a low patch
        // cap. Padding must never change which rows participate in attention.
        let tile = n.next_multiple_of(64);
        let mut base = self.semantic.allocate(capacity.max(tile), tile)?;
        let mut ralm = self.bank.stack(Kind::Residual, capacity, n)?;
        let mut encoder = self.bank.stack(Kind::Local, 5, 5)?;
        let mut dit = self.bank.stack(Kind::Dit, 22, 22)?;
        let (hidden, mut semantic) = base.step(Input::Embeddings(&prompt), 0, false)?;
        let adapted = acoustic::adapt(w, &hidden);
        let (residual, mut acoustic) = ralm.forward(&acoustic::residual_prompt(
            w,
            &adapted,
            voice.slot.is_some(),
        ))?;
        #[cfg(test)]
        {
            out.trace
                .insert("ids", ids.iter().map(|v| *v as f32).collect());
            out.trace.insert("semantic", hidden);
            out.trace.insert("adapted", adapted.clone());
            out.trace.insert("residual", residual.clone());
        }
        let mut h = adapted[(n - 1) * 2048..].to_vec();
        voice.apply(&mut h);
        let mut r = residual[(n - 1) * 2048..].to_vec();
        let mut noise = noise::Patches::new(options.rng, options.seed, options.max_patches)?;
        let mut latent = vec![];
        let mut flow = Timing::default();
        let mut flow_ms = 0.;
        let mut first_patch_ms = 0.;
        let mut stops = vec![];
        let mut reason = "max_len";
        for step in 0..options.max_patches {
            let mu = voice.condition(w, &h, &r);
            let previous = if latent.is_empty() {
                &[0.; 256][..]
            } else {
                &latent[latent.len() - 256..]
            };
            let z = noise.patch(step);
            #[cfg(test)]
            {
                out.trace.entry("mu").or_default().extend_from_slice(&mu);
                out.trace.entry("noise").or_default().extend_from_slice(&z);
            }
            let patch = schedule.sample(&mut dit, w, &mu, previous, z, options.cfg)?;
            if step == 0 {
                first_patch_ms = elapsed(t);
            }
            add_time(&mut flow, patch.timing);
            flow_ms += patch.wall_ms;
            let x = patch.x;
            #[cfg(test)]
            let mut x = x;
            #[cfg(test)]
            {
                // Measure this step's prediction before replacing only the
                // feedback path with the official latent for diagnostics.
                out.trace.entry("latent").or_default().extend_from_slice(&x);
                if let Some(reference) = history {
                    x.copy_from_slice(&reference[step * 256..][..256]);
                }
            }
            let (local, local_t) = acoustic::encode(w, &mut encoder, &x)?;
            add_time(&mut acoustic, local_t);
            #[cfg(test)]
            if step == 0 {
                out.trace.insert("velocity", patch.velocity);
                out.trace.insert("local", local.clone());
            }
            latent.extend(x);
            let probability = acoustic::stop(w, &h, &r);
            ensure!(probability.is_finite(), "nonfinite stop probability");
            stops.push(probability);
            if step > 2 && probability >= 0.5 {
                reason = "stop_hysteresis";
                break;
            }
            if step + 1 == options.max_patches {
                break;
            }
            let embedded = acoustic::linear(w, "enc_to_tslm_proj", &local, 1024);
            let (hidden, tt) = base.step(Input::Embeddings(&embedded), n + step, false)?;
            add_time(&mut semantic, tt);
            h = acoustic::quantize(w, &acoustic::adapt(w, &hidden));
            voice.apply(&mut h);
            let (next, tt) = ralm.forward(&acoustic::residual_step(w, &h, &local))?;
            add_time(&mut acoustic, tt);
            r = next;
        }
        let begin = Instant::now();
        let audio = self.vae.decode(&latent)?;
        let vae_ms = elapsed(begin);
        out.chunks.push(Metrics {
            tokens: n,
            patches: stops.len(),
            reason,
            stop_probabilities: stops,
            semantic,
            acoustic,
            flow_small_dispatches: flow.flow_small_dispatches,
            flow,
            flow_ms,
            first_patch_ms,
            vae_ms,
            wall_ms: elapsed(t),
            samples: audio.len(),
            pause_samples: 0,
        });
        out.audio.extend(audio);
        Ok(())
    }
}

impl<E: Engine> Synthesize for Native<E> {
    fn speak(
        &self,
        parts: &[String],
        speaker: Option<&[f32; 192]>,
        options: Options,
        #[cfg(test)] history: Option<&[f32]>,
    ) -> Result<Speech> {
        let t = Instant::now();
        let mut out = Speech {
            audio: vec![],
            chunks: vec![],
            wall_ms: 0.,
            #[cfg(test)]
            trace: HashMap::new(),
        };
        let voice = Voice::new(&self.w, speaker);
        let schedule = Schedule::new(&self.w, options.steps);
        for (i, chunk) in parts.iter().enumerate() {
            #[cfg(target_os = "macos")]
            objc2::rc::autoreleasepool(|_| {
                self.chunk(
                    chunk,
                    &voice,
                    options,
                    &schedule,
                    &mut out,
                    #[cfg(test)]
                    history,
                )
            })?;
            #[cfg(not(target_os = "macos"))]
            self.chunk(
                chunk,
                &voice,
                options,
                &schedule,
                &mut out,
                #[cfg(test)]
                history,
            )?;
            if i + 1 < parts.len() {
                let pause = text::pause(chunk);
                out.chunks.last_mut().unwrap().pause_samples = pause;
                out.audio.resize(out.audio.len() + pause, 0.);
            }
        }
        out.wall_ms = elapsed(t);
        Ok(out)
    }
}
