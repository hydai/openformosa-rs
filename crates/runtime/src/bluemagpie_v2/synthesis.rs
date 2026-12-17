//! End-to-end BlueMagpie V2. All models stay in the calling process and
//! Metal work stays on the inference thread. No worker or language adapter.
pub(crate) mod profile;
mod pronunciation;

pub use crate::ops::interval::{MetalBatchClock, MetalInterval};
use profile::lap;
pub use profile::{ChunkProfile, CommandWindow, PlanProfile, Scheduling};

pub use super::acoustic::flow::{FlowOptions, FlowOutputTile, Profile as FlowProfile};
pub use super::acoustic::{SealProfile, SealThreads};
use super::{
    Encoder, EncoderWeights,
    acoustic::{
        AudioSeal, DecoderMode, English, MAX_FRAMES, MAX_SEAL_SAMPLES, NumberHead, Renderer,
        VoicePrior,
    },
    assembly::{Assembly, Marked, Sampling},
    binding::{
        Bindings, ResidentVoice, VoiceSchedule,
        switch::{CodeSwitch, Inline, IntegerPlan, NativePku, Selector, Taiwanese},
    },
    layout,
    markup::Markup,
    plain::Plain,
    rules, split,
};
use crate::TtsRng;
use anyhow::{Context, Result, ensure};
use pronunciation::MandarinReader;
use serde::{Deserialize, Serialize};
use std::{path::Path, thread, time::Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Metal,
    Tensor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceDevice {
    Cpu,
    Metal,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    pub seed: i64,
    pub rng: TtsRng,
    pub steps: usize,
    pub cfg: f64,
    pub max_chars: usize,
    pub continuity: bool,
    pub duration: Option<f64>,
    pub fit: layout::Fit,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: 17,
            rng: TtsRng::Cpu,
            steps: 8,
            cfg: 2.5,
            max_chars: 60,
            continuity: false,
            duration: None,
            fit: layout::Fit::Auto,
        }
    }
}

impl Options {
    pub fn validate(&self, text: &str) -> Result<()> {
        ensure!(
            !text.trim().is_empty() && text.len() <= split::MAX_BYTES && self.max_chars > 0,
            "invalid V2 input length"
        );
        ensure!(
            self.duration
                .is_none_or(|d| d > 0. && d <= MAX_SEAL_SAMPLES as f64 / 16000.),
            "invalid V2 duration"
        );
        ensure!(
            (1..=32).contains(&self.steps) && (self.cfg as f32).is_finite(),
            "invalid V2 steps or guidance"
        );
        Ok(())
    }
}

#[derive(Default, Serialize)]
pub struct Measurements {
    pub chunks: usize,
    pub voice_overlap: bool,
    pub plan_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan_profile: Option<PlanProfile>,
    pub flow_ms: f64,
    pub flow_gpu_ms: f64,
    pub flow_tensor_dispatches: usize,
    pub flow_small_dispatches: usize,
    pub flow_fused_dispatches: usize,
    /// Subset of flow_small_dispatches using an explicit output tile.
    pub flow_output_dispatches: usize,
    /// Active frames of each flow call, including any continuity prefix.
    pub flow_frames: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub flow_profile: Vec<super::acoustic::flow::Trace>,
    pub decode_ms: f64,
    pub score_ms: f64,
    pub seal_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seal_profile: Option<SealProfile>,
    pub synthesis_ms: f64,
}

/// Reuse the models across requests. The result is always marked 16 kHz mono.
pub struct Synthesizer {
    encoder: Encoder,
    renderer: Renderer,
    head: NumberHead,
    english: English,
    prior: VoicePrior,
    seal: AudioSeal,
    switch: CodeSwitch,
    selector: Selector,
    tokenizer: NativePku,
    reader: MandarinReader,
    taiwanese: Taiwanese,
    voice: ResidentVoice,
    bindings: Bindings,
    profile_plan: bool,
    profile_seal: bool,
    overlap_voice: bool,
    can_overlap_voice: bool,
}

#[cfg(target_os = "macos")]
struct Pipelines {
    speech: crate::ops::metal::Metal,
    speech_time: std::time::Duration,
    text: crate::ops::metal::Metal,
    text_time: std::time::Duration,
    tensor: bool,
    flow: FlowOptions,
}

#[cfg(target_os = "macos")]
impl Pipelines {
    fn prepare(tensor: bool, flow: FlowOptions, output: FlowOutputTile) -> Result<Self> {
        use crate::ops::metal::Metal;
        let start = Instant::now();
        let speech = Metal::speech(tensor, flow, output)?;
        let speech_time = start.elapsed();
        let start = Instant::now();
        let text = Metal::mixed_text(tensor)?;
        Ok(Self {
            speech,
            speech_time,
            text,
            text_time: start.elapsed(),
            tensor,
            flow,
        })
    }
}

impl Synthesizer {
    /// Prefer short TensorOps tiles and concurrent CPU voice sampling. Compile
    /// both pipelines before uploading either graph. Explicit loads stay strict.
    pub fn load_auto(root: &Path, voice: VoiceDevice) -> Result<(Self, Device, Option<String>)> {
        Self::load_selected(
            root,
            None,
            voice,
            FlowOptions::default(),
            FlowOutputTile::Inherit,
        )
    }

    pub fn load(root: &Path, device: Device) -> Result<Self> {
        Self::load_with_voice(root, device, VoiceDevice::Cpu)
    }

    pub fn load_with_voice(root: &Path, device: Device, voice: VoiceDevice) -> Result<Self> {
        Self::load_with_flow(root, device, voice, FlowOptions::default())
    }
    pub fn load_with_flow(
        root: &Path,
        device: Device,
        voice: VoiceDevice,
        flow: FlowOptions,
    ) -> Result<Self> {
        Self::load_with_flow_output(root, device, voice, flow, FlowOutputTile::Inherit)
    }

    /// Select an independent FFN output tile without changing the input projection.
    pub fn load_with_flow_output(
        root: &Path,
        device: Device,
        voice: VoiceDevice,
        flow: FlowOptions,
        output: FlowOutputTile,
    ) -> Result<Self> {
        output.validate(flow, device == Device::Tensor)?;
        ensure!(
            flow.profile == FlowProfile::Off || device != Device::Cpu,
            "flow profiling requires Metal"
        );
        Self::load_selected(root, Some(device), voice, flow, output).map(|x| x.0)
    }

    fn load_selected(
        root: &Path,
        requested: Option<Device>,
        voice: VoiceDevice,
        flow: FlowOptions,
        output: FlowOutputTile,
    ) -> Result<(Self, Device, Option<String>)> {
        let bundle = root.join("magpie-v2-7b54570");
        let decoder = root.join("magpie-v2-decoder");
        let (mut renderer, encoder, (reader, taiwanese), device, fallback) =
            thread::scope(|scope| -> Result<_> {
                let weights =
                    scope.spawn(|| EncoderWeights::open(&root.join("barbet-sft-25f6d3f")));
                let reader = scope.spawn(|| MandarinReader::load(root, &bundle));
                #[cfg(target_os = "macos")]
                let (pipelines, fallback) = match requested {
                    None => crate::ops::prefer_tensor(|tensor| {
                        Pipelines::prepare(
                            tensor,
                            FlowOptions {
                                small_tiles: tensor,
                                ..flow
                            },
                            output,
                        )
                    }),
                    Some(Device::Cpu) => (None, None),
                    Some(device) => (
                        Some(Pipelines::prepare(device == Device::Tensor, flow, output)?),
                        None,
                    ),
                };
                #[cfg(not(target_os = "macos"))]
                let fallback = {
                    let _ = (flow, output);
                    ensure!(
                        matches!(requested, None | Some(Device::Cpu)),
                        "V2 Metal requires macOS"
                    );
                    None::<String>
                };
                let cpu = || Renderer::cpu_with_decoder(&bundle, &decoder, DecoderMode::Preload);
                #[cfg(target_os = "macos")]
                let (speech, text, device) = if let Some(p) = pipelines {
                    let device = if p.tensor {
                        Device::Tensor
                    } else {
                        Device::Metal
                    };
                    let speech = Renderer::from_metal(
                        &bundle,
                        &decoder,
                        DecoderMode::Preload,
                        p.flow,
                        output,
                        p.speech,
                        p.speech_time,
                    );
                    (speech, Some((p.text, p.text_time)), device)
                } else {
                    (cpu(), None, Device::Cpu)
                };
                #[cfg(not(target_os = "macos"))]
                let (speech, device) = (cpu(), Device::Cpu);
                let weights = weights
                    .join()
                    .map_err(|_| anyhow::anyhow!("V2 encoder loader panicked"))?;
                let reader = reader
                    .join()
                    .map_err(|_| anyhow::anyhow!("V2 pronunciation loader panicked"))?;
                let speech = speech.context("V2 acoustic model")?;
                let weights = weights.context("V2 Barbet encoder")?;
                let reader = reader.context("V2 Mandarin tables")?;
                #[cfg(target_os = "macos")]
                let encoder = match text {
                    Some((engine, elapsed)) => {
                        let backend = format!("metal:{}", engine.name());
                        weights.build(engine, backend, elapsed, true)?
                    }
                    None => weights.cpu_mixed()?,
                };
                #[cfg(not(target_os = "macos"))]
                let encoder = weights.cpu_mixed()?;
                Ok((speech, encoder, reader, device, fallback))
            })?;
        renderer.load_timing(&root.join("magpie-v2-timing"))?;
        let mut model = Self {
            encoder,
            renderer,
            reader,
            taiwanese,
            head: NumberHead::load(&root.join("magpie-v2-head"))?,
            english: English::load(&root.join("magpie-v2-english"))?,
            prior: match voice {
                VoiceDevice::Cpu => VoicePrior::cpu(&root.join("magpie-v2-voice"))?,
                #[cfg(target_os = "macos")]
                VoiceDevice::Metal => VoicePrior::metal(&root.join("magpie-v2-voice"))?,
                #[cfg(not(target_os = "macos"))]
                VoiceDevice::Metal => anyhow::bail!("V2 Metal voice requires macOS"),
            },
            seal: AudioSeal::cpu(&root.join("magpie-v2-seal"))?,
            switch: CodeSwitch::load(&root.join("magpie-v2-switch"))?,
            selector: Selector::load(&root.join("magpie-v2-reading"))?,
            tokenizer: NativePku::load(
                &root.join("magpie-v2-pku"),
                &root.join("magpie-v2-features"),
                &root.join("magpie-v2-tokenizer"),
            )?,
            voice: ResidentVoice::load(&bundle)?,
            bindings: Bindings::load(&root.join("magpie-v2-binding"))?,
            profile_plan: false,
            profile_seal: false,
            overlap_voice: false,
            can_overlap_voice: device != Device::Cpu && voice == VoiceDevice::Cpu,
        };
        if requested.is_none() && device == Device::Tensor && voice == VoiceDevice::Cpu {
            model.set_voice_overlap(true)?;
        }
        Ok((model, device, fallback))
    }

    /// Include per-chunk planning timings in subsequent receipts.
    pub fn set_plan_profiling(&mut self, enabled: bool) {
        self.profile_plan = enabled;
    }

    /// Record stage times for the single, final CPU watermark pass.
    pub fn set_seal_profiling(&mut self, enabled: bool) {
        self.profile_seal = enabled;
    }

    /// Sample the seeded CPU speaker concurrently with Metal text work.
    pub fn set_voice_overlap(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.can_overlap_voice,
            "voice overlap requires Metal text and CPU voice"
        );
        self.overlap_voice = enabled;
        Ok(())
    }

    pub fn backend(&self) -> &str {
        &self.renderer.backend
    }

    pub fn voice_backend(&self) -> &str {
        &self.prior.backend
    }

    /// Drop every utterance's layout, voice and pending encoder rows on
    /// success or failure. Pronunciation and dictionary caches stay resident.
    pub fn synthesize(&mut self, text: &str, options: &Options) -> Result<(Marked, Measurements)> {
        self.synthesize_with_flow_output(text, options, self.renderer.flow_output)
    }

    /// Use the loaded output tile, or bypass Long16x32 for this utterance only.
    /// The selection belongs to the assembly, never to the resident Metal state.
    pub fn synthesize_with_flow_output(
        &mut self,
        text: &str,
        options: &Options,
        output: FlowOutputTile,
    ) -> Result<(Marked, Measurements)> {
        self.synthesize_with_execution(text, options, output, SealThreads::Four)
    }

    /// Select the Flow tile and AudioSeal worker count for just this utterance.
    pub fn synthesize_with_execution(
        &mut self,
        text: &str,
        options: &Options,
        output: FlowOutputTile,
        seal_threads: SealThreads,
    ) -> Result<(Marked, Measurements)> {
        self.renderer.flow_output.validate_request(output)?;
        let result = self.render(text, options, output, seal_threads);
        self.bindings.clear();
        self.voice.clear();
        self.head.clear_states();
        result
    }

    fn plan(
        &mut self,
        text: &str,
        options: &Options,
        tagged: bool,
        mut profile: Option<&mut PlanProfile>,
        mut clock: Instant,
    ) -> Result<layout::Request> {
        let scan = Markup::scan(text).context("V2 markup")?;
        let plans = rules::prepare(text, &scan)?;
        if let Some(p) = profile.as_deref_mut() {
            p.normalize_ms = lap(&mut clock);
        }
        thread::scope(|scope| {
            let mut speaker = VoiceSchedule::start(
                &mut self.prior,
                scope,
                options.seed as u32,
                options.rng,
                self.overlap_voice,
            )?;
            if let Some(p) = profile.as_deref_mut() {
                p.voice_start_ms = lap(&mut clock);
            }
            let readings = self.head.read(&self.encoder, text, &scan, &plans, false)?;
            if let Some(p) = profile.as_deref_mut() {
                p.numbers_ms = lap(&mut clock);
                readings.profile(p);
            }
            let (mut parts, rewrite) = Plain {
                parts: readings.parts,
                max_chars: options.max_chars,
                latin: true,
                split_words: true,
            }
            .normalize(scan.runs().len())?;
            if rewrite {
                self.english.rewrite(&mut parts.parts)?;
            }
            let (controls, request) = scan.resolve(parts)?;
            let cuts = request.split()?;
            ensure!(
                (1..=MAX_FRAMES).contains(&cuts.chunks.len()),
                "invalid V2 chunk count"
            );
            let chars: Vec<_> = request.text.chars().collect();
            let mut chunks = Vec::with_capacity(cuts.chunks.len());
            if let Some(p) = profile.as_deref_mut() {
                p.split_ms = lap(&mut clock);
            }
            for (i, chunk) in cuts.chunks.iter().enumerate() {
                let mut detail = profile.as_ref().map(|_| ChunkProfile::default());
                let input = Inline::from_chunk(&chars, &controls, chunk)?;
                let bound = self
                    .switch
                    .bind_local(
                        input,
                        &self.encoder,
                        &self.english,
                        &self.taiwanese,
                        tagged,
                        |question| {
                            IntegerPlan::new(question)?.resolve_local(
                                &self.selector,
                                &self.tokenizer,
                                |syllables, integers, oov| {
                                    self.reader.answer(syllables, integers, oov)
                                },
                            )
                        },
                    )
                    .with_context(|| format!("V2 pronunciation in chunk {}", i + 1))?;
                if let Some(c) = detail.as_mut() {
                    c.reading_ms = lap(&mut clock);
                }
                let voice = speaker.bind(&mut self.voice, &bound)?;
                if let Some(c) = detail.as_mut() {
                    c.voice_ms = lap(&mut clock);
                }
                let natural = self.bindings.prepare_local(
                    bound,
                    voice,
                    &self.encoder,
                    &self.renderer,
                    (&mut self.head, &mut self.english),
                    detail.as_mut(),
                )?;
                if let (Some(p), Some(c)) = (profile.as_deref_mut(), detail) {
                    p.chunks.push(c);
                    clock = Instant::now();
                }
                chunks.push(layout::Chunk {
                    a: chunk.a,
                    b: chunk.b,
                    natural,
                });
            }
            self.head.clear_states();
            Ok(layout::Request {
                length: chars.len(),
                chunks,
                cues: controls.anchors,
                duration: options.duration,
                fit: options.fit,
            })
        })
    }

    fn render(
        &mut self,
        text: &str,
        options: &Options,
        output: FlowOutputTile,
        seal_threads: SealThreads,
    ) -> Result<(Marked, Measurements)> {
        let start = Instant::now();
        options.validate(text)?;
        let (body, tagged) = self.taiwanese.normalize(text);
        let mut profile = self.profile_plan.then(PlanProfile::default);
        let req = self.plan(&body, options, tagged, profile.as_mut(), start)?;
        let layout_start = profile.as_ref().map(|_| Instant::now());
        ensure!(
            self.voice.seed()? == options.seed as u32,
            "V2 speaker seed mismatch"
        );
        let settings = Sampling::with_rng(
            options.seed as u64,
            options.rng,
            options.steps,
            options.cfg,
            !tagged,
        )?;
        let (mut assembly, layout) = Assembly::scheduled(&req, options.continuity, settings)?;
        assembly.flow_output = Some(output);
        self.bindings.schedule(&req, &layout)?;
        if let (Some(p), Some(time)) = (&mut profile, layout_start) {
            p.layout_ms = ms(time);
        }
        let mut stats = Measurements {
            plan_profile: profile,
            voice_overlap: self.overlap_voice,
            chunks: req.chunks.len(),
            plan_ms: ms(start),
            ..Default::default()
        };
        for _ in &req.chunks {
            let chunk = self
                .bindings
                .render_next(&self.encoder, &self.renderer, &mut assembly)?;
            stats.flow_frames.push(chunk.sampled.trace.frames);
            let r = chunk.sampled.rendered;
            stats.flow_ms += r.flow_ms;
            stats.flow_gpu_ms += r.flow_timing.gpu_ms;
            stats.flow_tensor_dispatches += r.flow_timing.tensor_dispatches;
            stats.flow_small_dispatches += r.flow_timing.flow_small_dispatches;
            stats.flow_fused_dispatches += r.flow_timing.flow_fused_dispatches;
            stats.flow_output_dispatches += r.flow_timing.flow_output_dispatches;
            if let Some(profile) = r.flow_profile {
                stats.flow_profile.push(profile);
            }
            stats.decode_ms += r.decode_ms;
            stats.score_ms += chunk.sampled.score_ms;
        }
        ensure!(self.bindings.is_empty(), "unfinished V2 chunks");
        stats.seal_profile = self.profile_seal.then(SealProfile::default);
        let audio =
            assembly.finish_with_seal(&self.seal, seal_threads, stats.seal_profile.as_mut())?;
        ensure!(audio.input != audio.output, "missing V2 watermark");
        stats.seal_ms = audio.wall_ms;
        stats.synthesis_ms = ms(start);
        Ok((audio, stats))
    }
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_invalid_requests_before_inference() {
        let mut req = Options::default();
        for text in ["", "  ", &"字".repeat(split::MAX_BYTES / 3 + 1)] {
            assert!(req.validate(text).is_err());
        }
        for seconds in [
            0.,
            -1.,
            f64::NAN,
            f64::INFINITY,
            MAX_SEAL_SAMPLES as f64 / 16000. + 0.1,
        ] {
            req.duration = Some(seconds);
            assert!(req.validate("甲").is_err());
        }
        req.duration = None;
        for n in [0, 33] {
            req.steps = n;
            assert!(req.validate("甲").is_err());
        }
        req.steps = 32;
        req.validate("甲").unwrap();
        req.cfg = f64::MAX;
        assert!(req.validate("甲").is_err());
        assert!(
            serde_json::from_str::<Options>(r#"{"duration":1,"cfg":0,"steps":7,"steps":1}"#)
                .is_err()
        );
    }
}
