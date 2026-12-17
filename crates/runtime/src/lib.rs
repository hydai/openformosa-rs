//! Native inference for the pinned Barbet Structured SFT release.
mod artifact;
pub use artifact::*;

mod graph;
mod ops;
use anyhow::{Result, ensure};
pub use graph::Checkpoint;
use graph::{Forward, Graph, Network};
pub use ops::Timing;
use std::path::Path;

pub struct Runtime;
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
    Ok(capacity * KV_BYTES + STATE_BYTES + scratch * 4)
}

impl Runtime {
    pub fn load(dir: &Path) -> Result<Model> {
        Model::cpu(Artifact::open(dir)?)
    }
}
impl Model {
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
    pub fn metal(artifact: Artifact, allow_cpu: bool) -> Result<Self> {
        #[cfg(target_os = "macos")]
        let error = {
            let start = std::time::Instant::now();
            match ops::metal::Metal::new() {
                Ok(engine) => {
                    let compile_ms = start.elapsed().as_secs_f64() * 1000.;
                    let backend = format!("metal:{}", engine.name());
                    let network = Box::new(Graph::new(engine, &artifact)?);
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
        let error = anyhow::anyhow!("Metal requires macOS");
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
        self.state = State::Running;
        let mut logits = Vec::new();
        let mut batches = ids.chunks(self.chunk).peekable();
        while let Some(batch) = batches.next() {
            let output = batches.peek().is_none();
            #[cfg(target_os = "macos")]
            let result =
                objc2::rc::autoreleasepool(|_| self.work.step(batch, self.position, output));
            #[cfg(not(target_os = "macos"))]
            let result = self.work.step(batch, self.position, output);
            match result {
                Ok((values, t)) => {
                    logits = values;
                    self.position += batch.len();
                    self.timing.encode_ms += t.encode_ms;
                    self.timing.wait_ms += t.wait_ms;
                    self.timing.gpu_ms += t.gpu_ms;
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
