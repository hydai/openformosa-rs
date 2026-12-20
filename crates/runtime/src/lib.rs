//! Native Barbet, BlackBear-Flash and BlackBear inference.
mod artifact;
pub mod blackbear;
pub mod bluemagpie;
pub mod bluemagpie_v2;
pub mod flash;
#[cfg(feature = "ocr")]
pub mod sikadeer;
pub mod wav;
pub use artifact::*;
pub use bluemagpie::noise::TtsRng;

mod graph;
mod ops;
use anyhow::{Result, ensure};
pub use graph::{Checkpoint, DecodeBatch};
use graph::{Forward, Graph, Input, Network};
pub use ops::Timing;
use std::path::Path;

pub struct Runtime;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodeKernel {
    Standard,
    Prefetch,
    Int8Mlp,
    #[cfg(any(test, feature = "blackbear-validation"))]
    Int8HalfHead,
    #[cfg(any(test, feature = "blackbear-validation"))]
    Int8HalfAttention,
    #[cfg(any(test, feature = "blackbear-validation"))]
    Int8FusedMlp,
    #[cfg(any(test, feature = "blackbear-validation"))]
    Int8Prefetch,
    #[cfg(any(test, feature = "blackbear-validation"))]
    Int8HalfAttentionPrefetch,
    AudioPrefix,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct MetalOptions {
    pub split_k: bool,
    pub tensor_ops: bool,
}
pub struct Model {
    pub artifact: Artifact,
    network: Box<dyn Network>,
    pub backend: String,
    pub compile_ms: f64,
    pub fallback: Option<String>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Ready,
    Running,
    Finished,
    Cancelled,
    Failed,
}

pub struct Session<'a> {
    work: Box<dyn Forward + 'a>,
    capacity: usize,
    chunk: usize,
    position: usize,
    state: State,
    timing: Timing,
}

// Keep the test workload bounded independently of the model's advertised 1M context.
pub const MAX_CONTEXT: usize = 8192;
pub const MAX_CHUNK: usize = 1024;

pub fn session_bytes(capacity: usize, chunk: usize) -> Result<usize> {
    ensure!(
        (1..=MAX_CONTEXT).contains(&capacity),
        "request must fit 1..={MAX_CONTEXT} positions"
    );
    ensure!(
        (1..=MAX_CHUNK).contains(&chunk),
        "chunk must fit 1..={MAX_CHUNK} tokens"
    );
    let rows = chunk.min(capacity);
    // One outstanding pass. Includes the CPU attention scores and host logits copy.
    let scratch = rows * (1 + 128 + 1536 + 3072 + 2048 + 2 * 5120 + 2 * 128 + 24 + capacity)
        + 3 * HIDDEN
        + VOCAB * 2;
    let extra = graph::attention_scratch(capacity).saturating_sub(rows * 2048);
    Ok(capacity * KV_BYTES + STATE_BYTES + (scratch + extra) * 4)
}

impl Runtime {
    pub fn load(dir: &Path) -> Result<Model> {
        Model::cpu(Artifact::open(dir)?)
    }
}
impl Model {
    /// Independent prompts sharing Barbet's read-only projections at decode time.
    pub fn decode_batch(&self, width: usize) -> Result<Box<dyn DecodeBatch + '_>> {
        self.network.decode_batch(width)
    }

    pub fn cpu(artifact: Artifact) -> Result<Self> {
        let network = Box::new(Graph::new(ops::cpu::Cpu, &artifact)?);
        Ok(Self {
            artifact,
            network,
            backend: "cpu".into(),
            compile_ms: 0.,
            fallback: None,
        })
    }
    pub fn metal(artifact: Artifact, allow_cpu: bool, options: MetalOptions) -> Result<Self> {
        Self::metal_impl(artifact, allow_cpu, options, DecodeKernel::Standard)
    }
    fn metal_impl(
        artifact: Artifact,
        allow_cpu: bool,
        options: MetalOptions,
        kernel: DecodeKernel,
    ) -> Result<Self> {
        ensure!(
            kernel == DecodeKernel::Standard || !options.split_k,
            "conflicting decode kernels"
        );
        #[cfg(target_os = "macos")]
        let error = {
            let start = std::time::Instant::now();
            use ops::metal::Metal;
            let (engine, int8) = match kernel {
                DecodeKernel::Standard | DecodeKernel::AudioPrefix => {
                    (Metal::new(options.tensor_ops), false)
                }
                DecodeKernel::Prefetch => (Metal::blackbear_prefetch(options.tensor_ops), false),
                DecodeKernel::Int8Mlp => (Metal::blackbear_int8(options.tensor_ops), true),
                #[cfg(any(test, feature = "blackbear-validation"))]
                DecodeKernel::Int8Prefetch | DecodeKernel::Int8HalfAttentionPrefetch => {
                    (Metal::blackbear_int8_prefetch(), true)
                }
                #[cfg(any(test, feature = "blackbear-validation"))]
                DecodeKernel::Int8HalfHead
                | DecodeKernel::Int8HalfAttention
                | DecodeKernel::Int8FusedMlp => (Metal::blackbear_int8(options.tensor_ops), true),
            };
            match engine {
                Ok(mut engine) => {
                    engine.split_k = options.split_k;
                    #[cfg(any(test, feature = "blackbear-validation"))]
                    if kernel == DecodeKernel::Int8FusedMlp {
                        engine.fuse_int8_mlp = true;
                    }
                    let compile_ms = start.elapsed().as_secs_f64() * 1000.;
                    let backend = format!("metal:{}", engine.name());
                    let network = Box::new(Graph::new(engine, &artifact)?);
                    if int8 {
                        network.pack_int8()?;
                    }
                    #[cfg(any(test, feature = "blackbear-validation"))]
                    if kernel == DecodeKernel::Int8HalfHead {
                        network.pack_half_head()?;
                    }
                    #[cfg(any(test, feature = "blackbear-validation"))]
                    if matches!(
                        kernel,
                        DecodeKernel::Int8HalfAttention | DecodeKernel::Int8HalfAttentionPrefetch
                    ) {
                        network.pack_half_attention()?;
                    }
                    return Ok(Self {
                        artifact,
                        network,
                        backend,
                        compile_ms,
                        fallback: None,
                    });
                }
                Err(e) => e,
            }
        };
        #[cfg(not(target_os = "macos"))]
        let error = anyhow::anyhow!("Metal requires macOS ({options:?})");
        if !allow_cpu {
            return Err(error);
        }
        let mut model = Self::cpu(artifact)?;
        model.fallback = Some(error.to_string());
        Ok(model)
    }
    pub fn session(&self, capacity: usize, chunk: usize) -> Result<Session<'_>> {
        session_bytes(capacity, chunk)?;
        let chunk = chunk.min(capacity);
        Ok(Session {
            work: self.network.allocate(capacity, chunk)?,
            capacity,
            chunk,
            position: 0,
            state: State::Ready,
            timing: Timing::default(),
        })
    }
}
impl Session<'_> {
    pub fn state(&self) -> State {
        self.state
    }
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn timing(&self) -> Timing {
        self.timing
    }
    fn active(&self) -> Result<()> {
        ensure!(
            matches!(self.state, State::Ready | State::Running),
            "session {:?}, call reset first",
            self.state
        );
        Ok(())
    }
    pub fn push(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.active()?;
        ensure!(
            !ids.is_empty() && ids.len() <= self.capacity - self.position,
            "empty input or cache capacity exceeded"
        );
        ensure!(
            ids.iter().all(|id| (*id as usize) < TOKENS),
            "invalid token ID"
        );
        self.feed(ids.chunks(self.chunk).map(Input::Ids))
    }

    // The BlackBear caller owns the complete input and guards the logical
    // context limit before skipping rows. No generated ID is ever reusable.
    // A new checkpoint can be prepared even when there were no rows to reuse.
    fn begin_caption(&mut self, prefix: &[f32], suffix: usize) -> Result<bool> {
        ensure!(
            matches!(self.state, State::Ready | State::Finished)
                && prefix.len().is_multiple_of(HIDDEN)
                && prefix.len() / HIDDEN + suffix <= self.capacity,
            "invalid caption state or capacity"
        );
        if let Some(past) = self.work.audio_prefix(prefix, suffix)? {
            self.position = past;
            self.timing = Timing::default();
            self.state = State::Ready;
            Ok(true)
        } else {
            self.reset();
            Ok(false)
        }
    }
    fn push_embeddings(&mut self, data: &[f32]) -> Result<Vec<f32>> {
        self.active()?;
        ensure!(
            !data.is_empty()
                && data.len().is_multiple_of(HIDDEN)
                && data.len() / HIDDEN <= self.capacity - self.position
                && data.iter().all(|x| x.is_finite()),
            "invalid embedding shape, value or capacity"
        );
        self.feed(data.chunks(self.chunk * HIDDEN).map(Input::Embeddings))
    }

    fn feed<'b>(&mut self, input: impl Iterator<Item = Input<'b>>) -> Result<Vec<f32>> {
        self.state = State::Running;
        let mut logits = Vec::new();
        let mut batches = input.peekable();
        while let Some(batch) = batches.next() {
            let rows = match batch {
                Input::Ids(v) => v.len(),
                Input::Embeddings(v) => v.len() / HIDDEN,
            };
            let output = batches.peek().is_none();
            #[cfg(target_os = "macos")]
            let result =
                objc2::rc::autoreleasepool(|_| self.work.step(batch, self.position, output));
            #[cfg(not(target_os = "macos"))]
            let result = self.work.step(batch, self.position, output);
            match result {
                Ok((values, t)) => {
                    logits = values;
                    self.position += rows;
                    self.timing.encode_ms += t.encode_ms;
                    self.timing.wait_ms += t.wait_ms;
                    self.timing.gpu_ms += t.gpu_ms;
                    self.timing.tensor_dispatches += t.tensor_dispatches;
                    self.timing.split_attention_calls += t.split_attention_calls;
                    self.timing.prefetch_calls += t.prefetch_calls;
                    self.timing.int8_mlp_calls += t.int8_mlp_calls;
                    #[cfg(any(test, feature = "blackbear-validation"))]
                    {
                        self.timing.half_head_calls += t.half_head_calls;
                        self.timing.half_attention_calls += t.half_attention_calls;
                        self.timing.fused_mlp_calls += t.fused_mlp_calls;
                    }
                    #[cfg(test)]
                    {
                        if t.int8_token_dispatches != 0 {
                            let counts =
                                (t.int8_mlp_calls, t.fused_mlp_calls, t.int8_token_dispatches);
                            assert!(
                                matches!(
                                    (counts, t.prefetch_calls),
                                    ((87, 0, 469), 0 | 22) | ((87, 29, 411), 0)
                                ),
                                "unexpected single-token projections, fusions, dispatches: {counts:?}, prefetch: {}",
                                t.prefetch_calls
                            );
                        }
                        self.timing.int8_token_dispatches += t.int8_token_dispatches;
                    }
                }
                Err(e) => {
                    self.state = State::Failed;
                    return Err(e);
                }
            }
        }
        if !logits.iter().all(|x| x.is_finite()) {
            self.state = State::Failed;
            anyhow::bail!("non-finite logits at position {}", self.position);
        }
        Ok(logits)
    }
    /// Greedy continuation. The EOS token is consumed as a stop signal and excluded from output.
    pub fn generate(&mut self, input: &[u32], limit: usize) -> Result<Vec<u32>> {
        self.active()?;
        ensure!(
            limit > 0
                && !input.is_empty()
                && input.len().saturating_add(limit - 1) <= self.capacity - self.position,
            "empty input or generation exceeds session capacity"
        );
        let mut logits = self.push(input)?;
        let mut generated = Vec::new();
        for step in 0..limit {
            let id = greedy(&logits).inspect_err(|_| self.state = State::Failed)?;
            if id == EOS {
                break;
            }
            generated.push(id);
            if step + 1 < limit {
                logits = self.push(&[id])?;
            }
        }
        self.finish()?;
        Ok(generated)
    }

    pub fn checkpoint(&self) -> Result<Checkpoint> {
        ensure!(self.state == State::Running, "no active checkpoint");
        Ok(self.work.checkpoint(self.position))
    }
    pub fn finish(&mut self) -> Result<()> {
        self.active()?;
        self.state = State::Finished;
        Ok(())
    }
    pub fn cancel(&mut self) -> Result<()> {
        self.active()?;
        self.state = State::Cancelled;
        Ok(())
    }
    pub fn reset(&mut self) {
        self.work.reset();
        self.position = 0;
        self.state = State::Ready;
        self.timing = Timing::default();
    }
}

pub fn greedy(logits: &[f32]) -> Result<u32> {
    ensure!(logits.len() == VOCAB, "wrong logits length");
    let mut best = 0;
    for (i, &value) in logits.iter().enumerate() {
        if value > logits[best] {
            best = i;
        }
    }
    ensure!(best < TOKENS, "greedy selected padded ID {best}");
    Ok(best as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(crate) fn snapshot() -> std::path::PathBuf {
        std::env::var_os("BARBET_MODEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local/barbet-sft-75c13b1")
            })
    }

    #[test]
    fn capacity_and_padded_vocabulary() {
        assert!(session_bytes(8192, 1024).is_ok());
        for (cap, chunk) in [
            (0, 1),
            (1, 0),
            (8193, 1),
            (1, 1025),
            (usize::MAX, usize::MAX),
        ] {
            assert!(session_bytes(cap, chunk).is_err());
        }
        let mut logits = vec![0.; VOCAB];
        assert_eq!(greedy(&logits).unwrap(), 0);
        logits[TOKENS] = 100.;
        assert!(greedy(&logits).is_err());
    }

    fn short_prompts(model: &Model) -> Result<()> {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/barbet-short.json"))?;
        assert_eq!(fixture["revision"], model.artifact.inventory.revision);
        for case in fixture["cases"].as_array().unwrap() {
            let ids = model.artifact.prompt(
                case["prompt"].as_str().unwrap(),
                case["chat"].as_bool().unwrap(),
            )?;
            assert_eq!(serde_json::json!(ids), case["input_ids"]);
            let limit = fixture["limit"].as_u64().unwrap() as usize;
            let mut session = model.session(ids.len() + limit - 1, 256)?;
            let output = session.generate(&ids, limit)?;
            assert_eq!(session.state(), State::Finished);
            assert_eq!(serde_json::json!(output), case["output_ids"]);
            assert_eq!(model.artifact.decode(&output, true)?, case["text"]);
            assert_eq!(
                if output.len() < limit { "eos" } else { "limit" },
                case["stop"]
            );
        }
        Ok(())
    }

    fn interleaved(model: Model) -> Result<()> {
        short_prompts(&model)?;
        let mut a = model.session(8, 8)?;
        let mut b = model.session(8, 1)?;
        let one = model.artifact.encode("臺灣的玉山")?;
        let two = model.artifact.encode("Rust 跑")?;
        assert!(a.push(&[]).is_err());
        assert!(a.push(&[TOKENS as u32]).is_err());
        assert!(a.push(&[0; 9]).is_err());
        assert_eq!(a.position(), 0);
        let first = a.push(&one)?;
        let second = b.push(&two)?;
        let cont = a.push(&[greedy(&first)?])?;
        let other = b.push(&[greedy(&second)?])?;
        a.finish()?;
        assert!(a.finish().is_err());
        assert!(a.push(&one).is_err());
        b.cancel()?;
        assert!(b.push(&two).is_err());
        assert!(b.finish().is_err());
        b.reset();
        a.reset();
        assert_eq!(a.state(), State::Ready);
        assert!(a.checkpoint().is_err());
        assert_eq!(first, a.push(&one)?);
        assert_eq!(cont, a.push(&[greedy(&first)?])?);
        assert_eq!(second, b.push(&two)?);
        assert_eq!(other, b.push(&[greedy(&second)?])?);
        b.reset();
        let tokenwise = b.push(&one)?;
        assert_eq!(greedy(&first)?, greedy(&tokenwise)?);
        let max = first
            .iter()
            .zip(&tokenwise)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        assert!(max <= 1e-4, "chunk delta {max}");
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned model weights"]
    fn cpu_sessions() -> Result<()> {
        interleaved(Runtime::load(&snapshot())?)
    }

    #[test]
    #[cfg(target_os = "macos")]
    #[ignore = "requires pinned model weights and Metal"]
    fn metal_sessions() -> Result<()> {
        interleaved(Model::metal(
            Artifact::open(&snapshot())?,
            false,
            MetalOptions::default(),
        )?)
    }
}
