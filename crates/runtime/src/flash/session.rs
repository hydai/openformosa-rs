use super::{
    CHUNK, Frontend,
    frontend::{CAPACITY, KEEP},
    network::{Forward, Graph, Network},
    weights::Weights,
};
use crate::{State, Timing};
use anyhow::{Result, ensure};
use std::path::Path;
use tokenizers::Tokenizer;

pub struct Snapshot(Weights, Tokenizer);

impl Snapshot {
    pub fn open(dir: &Path) -> Result<Self> {
        let (weights, tokenizer) = Weights::open(dir)?;
        Ok(Self(weights, tokenizer))
    }
}

/// Tuning for the FP32 Flash encoder. Defaults prefer TensorOps when available.
#[derive(Clone, Copy, Debug)]
pub struct MetalOptions {
    /// None tries Metal 4 first and retries ordinary Metal on setup failure.
    /// Some(true) requires TensorOps, Some(false) skips it.
    pub tensor_ops: Option<bool>,
    /// Retain fixed prompts and a single idle, growable acoustic workspace.
    pub reuse_workspace: bool,
    /// Fuse bias and greedy CTC selection on Metal and read back one ID per frame.
    pub gpu_argmax: bool,
}

impl Default for MetalOptions {
    fn default() -> Self {
        Self {
            tensor_ops: None,
            reuse_workspace: true,
            gpu_argmax: true,
        }
    }
}

#[cfg(any(target_os = "macos", test))]
fn select_metal<T>(
    tensor_ops: Option<bool>,
    mut build: impl FnMut(bool) -> Result<T>,
) -> Result<(T, bool, Option<String>)> {
    match tensor_ops {
        Some(enabled) => Ok((build(enabled)?, enabled, None)),
        None => match build(true) {
            Ok(engine) => Ok((engine, true, None)),
            Err(reason) => Ok((build(false)?, false, Some(reason.to_string()))),
        },
    }
}

/// Compile the pipelines on the calling thread while another thread verifies a snapshot.
/// Loading keeps verification errors ahead of backend errors and uploads only verified weights.
pub struct PreparedMetal {
    #[cfg(target_os = "macos")]
    options: MetalOptions,
    #[cfg(target_os = "macos")]
    selection: Result<(crate::ops::metal::Metal, bool, Option<String>)>,
}

impl PreparedMetal {
    pub fn new(options: MetalOptions) -> Self {
        #[cfg(not(target_os = "macos"))]
        let _ = options;
        Self {
            #[cfg(target_os = "macos")]
            options,
            #[cfg(target_os = "macos")]
            selection: select_metal(options.tensor_ops, crate::ops::metal::Metal::flash),
        }
    }

    pub fn load(self, snapshot: Snapshot, allow_cpu: bool) -> Result<Model> {
        #[cfg(target_os = "macos")]
        let error = match self.selection {
            Ok((engine, tensor_ops, tensor_fallback)) => {
                let backend = format!("metal:{}", engine.name());
                let network = Box::new(Graph::configured(
                    engine,
                    &snapshot.0,
                    self.options.reuse_workspace,
                    self.options.gpu_argmax,
                )?);
                return Ok(Model {
                    network,
                    frontend: Frontend::default(),
                    tokenizer: snapshot.1,
                    backend,
                    fallback: None,
                    tensor_ops,
                    tensor_fallback,
                });
            }
            Err(e) => e,
        };
        #[cfg(not(target_os = "macos"))]
        let error = anyhow::anyhow!("Metal requires macOS");
        if !allow_cpu {
            return Err(error);
        }
        let mut model = Model::cpu(snapshot)?;
        model.fallback = Some(error.to_string());
        Ok(model)
    }
}

pub struct Model {
    network: Box<dyn Network>,
    frontend: Frontend,
    tokenizer: Tokenizer,
    pub backend: String,
    pub fallback: Option<String>,
    /// Pipeline availability. Per-event timings report actual tile dispatches.
    pub tensor_ops: bool,
    pub tensor_fallback: Option<String>,
}

impl Model {
    pub fn cpu(Snapshot(weights, tokenizer): Snapshot) -> Result<Self> {
        let network = Box::new(Graph::new(crate::ops::cpu::Cpu, &weights)?);
        Ok(Self {
            network,
            frontend: Frontend::default(),
            tokenizer,
            backend: "cpu".into(),
            fallback: None,
            tensor_ops: false,
            tensor_fallback: None,
        })
    }
    pub fn metal(snapshot: Snapshot, allow_cpu: bool, tensor_ops: bool) -> Result<Self> {
        Self::metal_with_options(
            snapshot,
            allow_cpu,
            MetalOptions {
                tensor_ops: Some(tensor_ops),
                ..MetalOptions::default()
            },
        )
    }

    pub fn metal_with_options(
        snapshot: Snapshot,
        allow_cpu: bool,
        options: MetalOptions,
    ) -> Result<Self> {
        PreparedMetal::new(options).load(snapshot, allow_cpu)
    }
    /// A session owns one fixed prompt and a private, bounded acoustic workspace.
    pub fn session(&self, language: &str) -> Result<Session<'_>> {
        Session::new(
            &self.frontend,
            self.network.as_ref(),
            &self.tokenizer,
            language,
        )
    }
}

#[derive(Debug)]
pub struct Event {
    pub sequence: usize,
    pub is_final: bool,
    /// Stable suffix for a committed event, complete transcript for final.
    pub text: String,
    /// Only these new frames and collapsed IDs belong to this event.
    pub frame_ids: Vec<u32>,
    pub ids: Vec<u32>,
    pub timing: Timing,
}

#[derive(Default)]
struct Ctc {
    last: Option<u32>,
    ids: Vec<u32>,
    text: String,
}
impl Ctc {
    fn collapse(&mut self, frames: &[u32]) -> Vec<u32> {
        let start = self.ids.len();
        for &id in frames {
            if id != 0 && self.last != Some(id) {
                self.ids.push(id);
            }
            self.last = Some(id);
        }
        self.ids[start..].to_vec()
    }
    fn commit(&mut self, decoded: &str, final_event: bool) -> Result<String> {
        // Byte-level tokenizers can end a chunk part-way through a UTF-8
        // scalar. Decode the complete prefix again when more IDs arrive.
        let mut text = decoded.trim();
        if !final_event {
            text = text.trim_end_matches('\u{fffd}').trim_end();
        }
        let Some(suffix) = text.strip_prefix(&self.text) else {
            anyhow::bail!("Flash tokenizer attempted to revise committed text");
        };
        self.text.push_str(suffix);
        Ok(if final_event {
            self.text.clone()
        } else {
            suffix.to_owned()
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Emission {
    Chunk,
    Finish,
    Whole,
}

pub struct Session<'a> {
    frontend: &'a Frontend,
    work: Box<dyn Forward + 'a>,
    tokenizer: &'a Tokenizer,
    history: Vec<i16>,
    tail: Vec<u32>,
    state: State,
    sequence: usize,
    ctc: Ctc,
}

impl<'a> Session<'a> {
    pub(super) fn new(
        frontend: &'a Frontend,
        network: &'a dyn Network,
        tokenizer: &'a Tokenizer,
        language: &str,
    ) -> Result<Self> {
        let work = network.start(language)?;
        Ok(Self {
            frontend,
            work,
            tokenizer,
            history: Vec::with_capacity(CAPACITY),
            tail: vec![],
            state: State::Ready,
            sequence: 0,
            ctc: Ctc::default(),
        })
    }
    pub fn state(&self) -> State {
        self.state
    }
    pub fn reset(&mut self) {
        self.history.clear();
        self.tail.clear();
        self.ctc = Ctc::default();
        self.sequence = 0;
        self.state = State::Ready;
    }
    fn active(&self) -> Result<()> {
        ensure!(
            matches!(self.state, State::Ready | State::Running),
            "session {:?}, call reset first",
            self.state
        );
        Ok(())
    }
    pub fn cancel(&mut self) -> Result<()> {
        self.active()?;
        self.reset();
        self.state = State::Cancelled;
        Ok(())
    }
    /// Direct 16 kHz signed PCM, equivalent to the upstream chunks argument.
    pub fn push(&mut self, mut pcm: &[i16]) -> Result<Vec<Event>> {
        self.active()?;
        let mut events = vec![];
        while !pcm.is_empty() {
            self.state = State::Running;
            let count = pcm.len().min(CHUNK - self.history.len() % CHUNK);
            self.history.extend_from_slice(&pcm[..count]);
            pcm = &pcm[count..];
            if self.history.len().is_multiple_of(CHUNK) {
                events.push(self.emit(Emission::Chunk)?);
                if self.history.len() > KEEP * CHUNK {
                    self.history.drain(..CHUNK);
                }
            }
        }
        Ok(events)
    }
    pub fn finish(&mut self) -> Result<Event> {
        self.active()?;
        self.emit(Emission::Finish)
    }
    /// Encode one short recording in a single pass, without replaying prefixes.
    pub fn transcribe(&mut self, pcm: &[i16]) -> Result<Event> {
        ensure!(
            self.state == State::Ready,
            "transcribe requires a fresh or reset session"
        );
        ensure!(
            pcm.len() <= CAPACITY,
            "recording exceeds {CAPACITY} samples, use push and finish"
        );
        self.history.extend_from_slice(pcm);
        self.emit(Emission::Whole)
    }
    fn emit(&mut self, mode: Emission) -> Result<Event> {
        let final_event = mode != Emission::Chunk;
        self.state = State::Failed;
        let (frames, timing) = if self.history.is_empty()
            || (mode == Emission::Finish && self.history.len().is_multiple_of(CHUNK))
        {
            // No new samples since the previous call. Its padded EOF rows
            // are now valid, including the empty-input case.
            (std::mem::take(&mut self.tail), Timing::default())
        } else {
            let features = self.frontend.extract(&self.history)?;
            let complete = self.history.len() / CHUNK;
            let committed = match mode {
                Emission::Whole => 0,
                Emission::Finish => complete,
                Emission::Chunk => complete - 1,
            };
            let first = features
                .encoder_frames()
                .take_while(|f| f.chunk <= committed)
                .count();
            let valid = features
                .encoder_frames()
                .skip(first)
                .take_while(|f| final_event || f.chunk <= complete)
                .count();
            #[cfg(target_os = "macos")]
            let (mut ids, time) =
                objc2::rc::autoreleasepool(|_| self.work.frame_ids(&features, first))?;
            #[cfg(not(target_os = "macos"))]
            let (mut ids, time) = self.work.frame_ids(&features, first)?;
            ensure!(
                ids.len() == features.encoder_frames().count() - first,
                "invalid Flash frame count"
            );
            self.tail = ids.split_off(valid);
            (ids, time)
        };
        let ids = self.ctc.collapse(&frames);
        let decoded = self
            .tokenizer
            .decode(&self.ctc.ids, true)
            .map_err(|e| anyhow::anyhow!("Flash decode: {e}"))?;
        let text = self.ctc.commit(&decoded, final_event)?;
        let sequence = self.sequence;
        self.sequence += 1;
        self.state = if final_event {
            State::Finished
        } else {
            State::Running
        };
        Ok(Event {
            sequence,
            is_final: final_event,
            text,
            frame_ids: frames,
            ids,
            timing,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tensor_policy_prefers_metal4_and_keeps_explicit_choices() -> Result<()> {
        let mut attempts = vec![];
        let mut build = |enabled: bool| {
            attempts.push(enabled);
            ensure!(!enabled, "unavailable");
            Ok(())
        };
        let (_, enabled, reason) = select_metal(None, &mut build)?;
        assert!(!enabled && reason.as_deref() == Some("unavailable"));
        assert!(select_metal(Some(true), &mut build).is_err());
        assert!(!select_metal(Some(false), build)?.1);
        assert_eq!(attempts, [true, false, true, false]);
        assert_eq!(select_metal(None, Ok)?, (true, true, None));
        assert!(select_metal::<()>(None, |_| anyhow::bail!("no GPU")).is_err());
        Ok(())
    }

    #[test]
    fn repeats_blank_and_incomplete_unicode() -> Result<()> {
        let mut c = Ctc::default();
        assert_eq!(c.collapse(&[7, 7]), [7]);
        assert_eq!(c.collapse(&[7, 0, 7]), [7]);
        assert!(c.collapse(&[0, 0, 0]).is_empty());
        assert_eq!(c.collapse(&[7, 7, 9]), [7, 9]);
        assert_eq!(c.ids, [7, 7, 7, 9]);
        let mut bytes = " 你好 台".as_bytes().to_vec();
        bytes.truncate(bytes.len() - 1);
        assert_eq!(c.commit(&String::from_utf8_lossy(&bytes), false)?, "你好");
        assert_eq!(c.commit(" 你好 台灣 ", false)?, " 台灣");
        assert!(c.commit("台灣", false).is_err());
        assert_eq!(c.commit(" 你好 台灣！ ", true)?, "你好 台灣！");
        Ok(())
    }
}
