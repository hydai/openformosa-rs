// Adapted from OpenFormosa BlackBear-ASR for native streaming and decoding. See adjacent NOTICE.
//! Experimental full BlackBear-ASR. The 18-block acoustic network produces
//! embeddings for its own FP32 Barbet decoder. Flash has a separate CTC API.
mod condition;
#[cfg(all(test, target_os = "macos"))]
mod decode_bench;
mod encoder;
mod profile;
#[cfg(test)]
mod tests;
mod text;
#[cfg(all(test, target_os = "macos"))]
pub(crate) use text::select;
mod weights;
mod windows;

use crate::{
    DecodeKernel, MAX_CONTEXT, MetalOptions, State, Timing,
    flash::{CHUNK, Frontend},
};
use anyhow::{Result, ensure};
use encoder::{Forward, Graph, Network, States};
pub use profile::{DecoderCall, EventProfile};
use std::time::Instant;
pub use text::{NO_SPEECH, Options};
pub use weights::{REFERENCE, Snapshot};

/// The one-pass window used by the upstream checkpoint.
pub const CAPACITY: usize = 30 * 16000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Whole,
    Incremental,
    Replay,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrefixPolicy {
    Off,
    Always,
    #[cfg(any(test, feature = "blackbear-validation"))]
    FullTile,
}

impl PrefixPolicy {
    fn save(self, _full_rows: usize) -> bool {
        match self {
            Self::Off => false,
            Self::Always => true,
            // Save at equality, before the next packet crosses a 64-row tile.
            #[cfg(any(test, feature = "blackbear-validation"))]
            Self::FullTile => _full_rows >= 64,
        }
    }
}

pub struct Model {
    net: Box<dyn Network>,
    decoder: crate::Model,
    tables: condition::Tables,
    frontend: Frontend,
    prefix: PrefixPolicy,
    pub fallback: Option<String>,
}

impl Model {
    pub fn cpu(snapshot: Snapshot) -> Result<Self> {
        let (net, tables) = Graph::new(crate::ops::cpu::Cpu, &snapshot.acoustic)?;
        let decoder = crate::Model::cpu(snapshot.decoder)?;
        Ok(Self {
            net: Box::new(net),
            tables,
            decoder,
            frontend: snapshot.acoustic.frontend()?,
            prefix: PrefixPolicy::Off,
            fallback: None,
        })
    }

    pub fn metal(snapshot: Snapshot, allow_cpu: bool, options: MetalOptions) -> Result<Self> {
        Self::metal_impl(snapshot, allow_cpu, options, DecodeKernel::Standard)
    }

    /// Experimental FP32 Metal checkpoint at the end of each incremental
    /// audio prefix. Replacement finals always decode from the beginning.
    pub fn metal_prefix(snapshot: Snapshot, tensor_ops: bool) -> Result<Self> {
        Self::metal_impl(
            snapshot,
            false,
            MetalOptions {
                tensor_ops,
                split_k: false,
            },
            DecodeKernel::AudioPrefix,
        )
    }

    /// D121 validation only. Delay checkpoints until one TensorOps tile is full.
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub fn metal_tile_prefix(snapshot: Snapshot) -> Result<Self> {
        let mut model = Self::metal_prefix(snapshot, true)?;
        model.prefix = PrefixPolicy::FullTile;
        Ok(model)
    }

    /// Explicit Metal-only decoder. Read eight KV positions at a time,
    /// retaining the serial online softmax order for each generated token.
    pub fn metal_prefetch(snapshot: Snapshot, tensor_ops: bool) -> Result<Self> {
        Self::metal_impl(
            snapshot,
            false,
            MetalOptions {
                tensor_ops,
                split_k: false,
            },
            DecodeKernel::Prefetch,
        )
    }

    /// Experimental INT8 MLP weights, with one FP32 scale per 32 entries.
    /// Retains FP32 prefills and adds about 734 MiB. Token choices may differ.
    pub fn metal_int8(snapshot: Snapshot, tensor_ops: bool) -> Result<Self> {
        Self::metal_impl(
            snapshot,
            false,
            MetalOptions {
                tensor_ops,
                split_k: false,
            },
            DecodeKernel::Int8Mlp,
        )
    }

    /// D123 validation only. INT8 MLP plus a separate FP16 output matrix.
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub fn metal_int8_half_head(snapshot: Snapshot) -> Result<Self> {
        Self::metal_validation(snapshot, DecodeKernel::Int8HalfHead)
    }

    /// D126 validation only. FP16 Q/K/V/O reads on the INT8 token path.
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub fn metal_int8_half_attention(snapshot: Snapshot) -> Result<Self> {
        Self::metal_validation(snapshot, DecodeKernel::Int8HalfAttention)
    }

    /// D128 validation only. Fuse the two INT8 inputs of SwiGLU for single IDs.
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub fn metal_int8_fused_mlp(snapshot: Snapshot) -> Result<Self> {
        Self::metal_validation(snapshot, DecodeKernel::Int8FusedMlp)
    }

    /// D129 validation only. Preserve FP32 prefill and prefetch K/V on INT8 token steps.
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub fn metal_int8_prefetch(snapshot: Snapshot) -> Result<Self> {
        Self::metal_validation(snapshot, DecodeKernel::Int8Prefetch)
    }

    /// D130 validation only. Combine D126 projections and D129 prefetch on single IDs.
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub fn metal_int8_half_attention_prefetch(snapshot: Snapshot) -> Result<Self> {
        Self::metal_validation(snapshot, DecodeKernel::Int8HalfAttentionPrefetch)
    }

    #[cfg(any(test, feature = "blackbear-validation"))]
    fn metal_validation(snapshot: Snapshot, kernel: DecodeKernel) -> Result<Self> {
        Self::metal_impl(
            snapshot,
            false,
            MetalOptions {
                tensor_ops: true,
                split_k: false,
            },
            kernel,
        )
    }

    fn metal_impl(
        snapshot: Snapshot,
        allow_cpu: bool,
        options: MetalOptions,
        kernel: DecodeKernel,
    ) -> Result<Self> {
        #[cfg(target_os = "macos")]
        let failure = match crate::ops::metal::Metal::flash(options.tensor_ops) {
            Ok(engine) => {
                let decoder =
                    crate::Model::metal_impl(snapshot.decoder, allow_cpu, options, kernel)?;
                let fallback = decoder.fallback.clone();
                let (net, tables): (Box<dyn Network>, _) = if fallback.is_some() {
                    let (graph, host) = Graph::new(crate::ops::cpu::Cpu, &snapshot.acoustic)?;
                    (Box::new(graph), host)
                } else {
                    let (graph, host) = Graph::new(engine, &snapshot.acoustic)?;
                    (Box::new(graph), host)
                };
                return Ok(Self {
                    net,
                    decoder,
                    tables,
                    frontend: snapshot.acoustic.frontend()?,
                    prefix: if kernel == DecodeKernel::AudioPrefix {
                        PrefixPolicy::Always
                    } else {
                        PrefixPolicy::Off
                    },
                    fallback,
                });
            }
            Err(e) => e,
        };
        #[cfg(not(target_os = "macos"))]
        let failure = anyhow::anyhow!("Metal requires macOS ({options:?}, {kernel:?})");
        if !allow_cpu {
            return Err(failure);
        }
        let mut model = Self::cpu(snapshot)?;
        model.fallback = Some(failure.to_string());
        Ok(model)
    }

    pub fn backend(&self) -> &str {
        &self.decoder.backend
    }

    pub fn session(&self, options: Options, mode: Mode) -> Result<Session<'_>> {
        #[cfg(target_os = "macos")]
        {
            objc2::rc::autoreleasepool(|_| self.prepare(options, mode))
        }
        #[cfg(not(target_os = "macos"))]
        self.prepare(options, mode)
    }

    fn prepare(&self, options: Options, mode: Mode) -> Result<Session<'_>> {
        let prompt = options.prompt()?;
        let routed =
            condition::condition(&self.tables, &self.decoder.artifact, &options.acoustic()?)?;
        let work = self.net.start(&routed, mode == Mode::Incremental)?;
        let lm = self.decoder.session(MAX_CONTEXT, 256)?;
        Ok(Session {
            model: self,
            options,
            mode,
            work,
            lm,
            prompt,
            state: State::Ready,
            sequence: 0,
            prefill: Default::default(),
            profile: None,
            #[cfg(any(test, feature = "blackbear-validation"))]
            trace: Default::default(),
            pcm: Vec::new(),
            states: States::default(),
            prev: String::new(),
            committed: String::new(),
        })
    }
}

#[derive(serde::Serialize)]
pub struct Event {
    pub sequence: usize,
    /// Cumulative partial agreement. On the final event show final_text instead.
    pub committed: String,
    pub partial: String,
    #[serde(rename = "final")]
    pub final_text: Option<String>,
    pub audio_rows: usize,
    pub decoder_steps: usize,
    pub encoder_timing: Timing,
    pub decoder_timing: Timing,
}

pub struct Session<'a> {
    model: &'a Model,
    options: Options,
    mode: Mode,
    work: Box<dyn Forward + 'a>,
    lm: crate::Session<'a>,
    prompt: String,
    state: State,
    sequence: usize,
    prefill: text::Prefill,
    profile: Option<Box<EventProfile>>,
    pcm: Vec<i16>,
    #[cfg(any(test, feature = "blackbear-validation"))]
    trace: (Vec<f32>, Vec<u32>),
    states: States,
    prev: String,
    committed: String,
}

impl Session<'_> {
    /// Number of instruction and acoustic rows skipped by the latest prefill.
    pub fn last_reused_rows(&self) -> usize {
        self.prefill.reused
    }

    /// Logical rows before reuse and whether a new checkpoint was produced.
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub fn last_prefill(&self) -> (usize, bool) {
        (self.prefill.rows, self.prefill.saved)
    }

    /// D131. Digest the latest event's untrimmed choices, including the stop ID.
    /// Called after timing the event. Only tests retain the first-step logits.
    #[cfg(feature = "blackbear-validation")]
    pub fn last_choice_sha256(&self) -> Option<String> {
        if self.trace.1.is_empty() || !matches!(self.state, State::Running | State::Finished) {
            return None;
        }
        let bytes: Vec<_> = self
            .trace
            .1
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        Some(crate::sha256(&bytes))
    }

    /// Opt in before pushing audio. Profiling adds no device synchronization.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profile = enabled.then(Box::default);
    }

    /// Only the most recent event is retained. Feed at most one complete
    /// 640 ms block per push to inspect every partial, then inspect finish().
    pub fn last_profile(&self) -> Option<&EventProfile> {
        self.profile.as_deref().filter(|p| {
            !p.calls.is_empty() && matches!(self.state, State::Running | State::Finished)
        })
    }

    pub fn state(&self) -> State {
        self.state
    }
    fn active(&self) -> Result<()> {
        ensure!(
            matches!(self.state, State::Ready | State::Running),
            "BlackBear session {:?}",
            self.state
        );
        Ok(())
    }
    /// Start the same task again. Prior acoustic cache rows become unreachable
    /// when the per-stage prefix lengths are zero, and are overwritten on use.
    pub fn reset(&mut self) {
        self.lm.reset();
        if let Some(p) = self.profile.as_mut() {
            p.calls.clear();
        }
        self.pcm.clear();
        self.states = States::default();
        self.state = State::Ready;
        self.prev.clear();
        self.committed.clear();
        self.sequence = 0;
        self.prefill = Default::default();
        #[cfg(any(test, feature = "blackbear-validation"))]
        {
            self.trace = Default::default();
        }
    }
    pub fn cancel(&mut self) -> Result<()> {
        self.active()?;
        self.state = State::Cancelled;
        Ok(())
    }
    pub fn push(&mut self, mut packet: &[i16]) -> Result<Vec<Event>> {
        self.active()?;
        ensure!(
            packet.len() <= CAPACITY - self.pcm.len(),
            "BlackBear single window exceeds 30 seconds"
        );
        if packet.is_empty() {
            return Ok(vec![]);
        }
        self.state = State::Running;
        if self.mode == Mode::Whole {
            self.pcm.extend_from_slice(packet);
            return Ok(vec![]);
        }
        let mut output = vec![];
        while !packet.is_empty() {
            let n = packet.len().min(CHUNK - self.pcm.len() % CHUNK);
            self.pcm.extend_from_slice(&packet[..n]);
            packet = &packet[n..];
            if self.pcm.len().is_multiple_of(CHUNK) {
                output.push(self.event(false)?);
            }
        }
        Ok(output)
    }
    pub fn finish(&mut self) -> Result<Event> {
        self.active()?;
        let event = self.event(true)?;
        self.state = State::Finished;
        Ok(event)
    }
    fn event(&mut self, eof: bool) -> Result<Event> {
        #[cfg(target_os = "macos")]
        let result = objc2::rc::autoreleasepool(|_| self.predict(eof));
        #[cfg(not(target_os = "macos"))]
        let result = self.predict(eof);
        result.inspect_err(|_| self.state = State::Failed)
    }
    fn predict(&mut self, eof: bool) -> Result<Event> {
        self.prefill = Default::default();
        let mut profile = self.profile.as_deref_mut();
        let start = profile.as_ref().map(|_| Instant::now());
        let incremental = self.mode == Mode::Incremental;
        if !incremental {
            self.states = States::default();
        }
        let encoder_timing = self.states.update(
            &mut *self.work,
            &self.model.frontend,
            &self.model.tables,
            &self.pcm,
            eof || !incremental,
        )?;
        if let (Some(p), Some(start)) = (profile.as_deref_mut(), start) {
            p.encoder_ms = start.elapsed().as_secs_f64() * 1000.;
            p.calls.clear();
        }
        let (result, decoder_timing, steps) = if self.pcm.is_empty() {
            (NO_SPEECH.to_string(), Timing::default(), 0)
        } else {
            let (prompt, answer, limit) = if eof {
                (&self.prompt[..], "", self.options.limit)
            } else {
                (
                    text::STREAM,
                    if incremental {
                        text::forced(&self.committed)
                    } else {
                        ""
                    },
                    160.min(self.options.limit),
                )
            };
            let result = text::decode(
                &self.model.decoder,
                &mut self.lm,
                &self.states.audio,
                text::Prompt {
                    instruction: prompt,
                    answer,
                    prefix: if incremental && !eof {
                        self.model.prefix
                    } else {
                        PrefixPolicy::Off
                    },
                },
                limit,
                profile,
            )?;
            self.prefill = result.prefill;
            #[cfg(test)]
            {
                self.trace.0 = result.first;
            }
            #[cfg(any(test, feature = "blackbear-validation"))]
            {
                self.trace.1 = result.ids;
            }
            (result.text, result.timing, result.steps)
        };
        let (partial, final_text) = if eof {
            (String::new(), Some(result))
        } else {
            let part = if text::drift(&self.options.language, &result) {
                String::new()
            } else {
                result
            };
            self.committed = text::agree(&self.committed, &self.prev, &part);
            self.prev.clone_from(&part);
            (part, None)
        };
        let event = Event {
            sequence: self.sequence,
            committed: final_text.clone().unwrap_or_else(|| self.committed.clone()),
            partial,
            final_text,
            audio_rows: self.states.audio.len() / crate::HIDDEN,
            decoder_steps: steps,
            encoder_timing,
            decoder_timing,
        };
        self.sequence += 1;
        Ok(event)
    }
}
