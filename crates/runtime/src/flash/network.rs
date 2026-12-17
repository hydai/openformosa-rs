//! One stride-2 input convolution, four conditioned encoder blocks, CTC.
//! CPU and Metal use the same validated graph, masking and session storage.
use super::{
    CLASSES, Features,
    frontend::CAPACITY,
    ops::FlashOp,
    stack::{Stage, project},
    weights::{LANGS, Weights},
};
use crate::ops::{Encoder, Engine, Op, Storage, Timing};
use anyhow::{Result, ensure};
use std::collections::HashMap;

const MAX_ROWS: usize = CAPACITY / 320;

pub(super) trait Network {
    fn start(&self, language: &str) -> Result<Box<dyn Forward + '_>>;
}
pub(super) trait Forward {
    // Only copy uncommitted rows back to the host.
    fn encode_from(&mut self, features: &Features, first: usize) -> Result<(Vec<f32>, Timing)>;
}

pub(super) struct Graph<E: Engine> {
    engine: E,
    weights: HashMap<String, E::Buffer>,
    lengths: HashMap<String, usize>,
}
impl<E: Engine> Graph<E> {
    pub(super) fn new(engine: E, weights: &Weights) -> Result<Self> {
        let mut tensors = HashMap::new();
        for (key, mut tensor) in weights.tensors() {
            ensure!(
                tensor.iter().all(|v| v.is_finite()),
                "{key}: non-finite Flash weight"
            );
            if key.starts_with("prompt.") {
                tensor.resize((tensor.len() / 384).next_multiple_of(16) * 384, 0.);
            }
            tensors.insert(key.to_owned(), engine.upload(tensor)?);
        }
        let lengths = LANGS
            .iter()
            .map(|l| (l.to_string(), weights.prompt_rows(l)))
            .collect();
        Ok(Self {
            engine,
            weights: tensors,
            lengths,
        })
    }
}

struct Workspace<'a, E: Engine> {
    model: &'a Graph<E>,
    stage: Stage<E::Buffer>,
    logits: E::Buffer,
}

impl<E: Engine> Network for Graph<E> {
    fn start(&self, language: &str) -> Result<Box<dyn Forward + '_>> {
        let Some(&tokens) = self.lengths.get(language) else {
            anyhow::bail!("unsupported language {language}")
        };

        let input = &self.weights[&format!("prompt.{language}")];
        Ok(Box::new(Workspace {
            model: self,
            stage: Stage::new(
                &self.engine,
                &self.weights,
                input,
                tokens,
                0,
                MAX_ROWS,
                false,
            )?,
            logits: self.engine.zeros(MAX_ROWS * CLASSES)?,
        }))
    }
}

impl<E: Engine> Forward for Workspace<'_, E> {
    fn encode_from(&mut self, features: &Features, first: usize) -> Result<(Vec<f32>, Timing)> {
        let frames: Vec<_> = features.encoder_frames().collect();
        let rows = frames.len();
        ensure!(
            first <= rows
                && rows > 0
                && rows <= MAX_ROWS
                && features.mel.len() == features.frames.len() * 128,
            "invalid Flash input"
        );
        let padded = rows.next_multiple_of(16);

        let cmd = self.model.engine.begin()?;
        let w = &self.model.weights;
        let h = self.stage.run(&cmd, w, &features.mel, &frames, 0)?;
        project(
            &cmd,
            &self.logits,
            h,
            &w["ctc.weight"],
            [padded, 640, CLASSES],
        );
        cmd.op(
            Op::Flash(FlashOp::Bias {
                rows,
                width: CLASSES,
                silu: false,
            }),
            &[&self.logits, &w["ctc.bias"]],
        );
        let timing = cmd.finish()?;
        let values = self.logits.read(first * CLASSES..rows * CLASSES);
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "non-finite Flash logits"
        );
        Ok((values, timing))
    }
}
