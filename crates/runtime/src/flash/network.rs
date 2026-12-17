//! One stride-2 input convolution, four conditioned encoder blocks, CTC.
//! CPU and Metal use the same validated graph, masking and session storage.
use super::{
    CLASSES, Features, Frame,
    frontend::CAPACITY,
    ops::FlashOp,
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

struct Prompt<B> {
    key: B,
    value: B,
}
struct Workspace<'a, E: Engine> {
    model: &'a Graph<E>,
    tokens: usize,
    prompts: Vec<Prompt<E::Buffer>>,
    input: E::Buffer,
    times: E::Buffer,
    hidden: E::Buffer,
    norm: E::Buffer,
    wide: E::Buffer,
    qkv: E::Buffer,
    condition: E::Buffer,
    a: E::Buffer,
    b: E::Buffer,
    gate: E::Buffer,
    logits: E::Buffer,
}

fn project<B>(cmd: &impl Encoder<B>, out: &B, x: &B, weight: &B, [rows, inner, cols]: [usize; 3]) {
    cmd.op(
        Op::Linear {
            rows,
            inner,
            cols,
            offset: 0,
        },
        &[out, x, weight],
    );
}

impl<E: Engine> Network for Graph<E> {
    fn start(&self, language: &str) -> Result<Box<dyn Forward + '_>> {
        let Some(&tokens) = self.lengths.get(language) else {
            anyhow::bail!("unsupported language {language}")
        };
        let padded = tokens.next_multiple_of(16);
        let mut prompts = Vec::new();
        // Instruction keys and values are fixed by language and layer.
        let cmd = self.engine.begin()?;
        let input = &self.weights[&format!("prompt.{language}")];
        for i in 0..4 {
            let prompt = Prompt {
                key: self.engine.zeros(padded * 384)?,
                value: self.engine.zeros(padded * 384)?,
            };
            for (name, dest) in [("key", &prompt.key), ("value", &prompt.value)] {
                let base = format!("stages.0.{i}.read_{name}");
                project(
                    &cmd,
                    dest,
                    input,
                    &self.weights[&format!("{base}.weight")],
                    [padded, 384, 384],
                );
                cmd.op(
                    Op::Flash(FlashOp::Bias {
                        rows: tokens,
                        width: 384,
                        silu: false,
                    }),
                    &[dest, &self.weights[&format!("{base}.bias")]],
                );
            }
            prompts.push(prompt);
        }
        cmd.finish()?;
        let alloc = |width| self.engine.zeros(MAX_ROWS * width);
        Ok(Box::new(Workspace {
            model: self,
            tokens,
            prompts,
            input: alloc(640)?,
            times: alloc(3)?,
            hidden: alloc(640)?,
            norm: alloc(640)?,
            wide: alloc(2560)?,
            qkv: alloc(1920)?,
            condition: alloc(384)?,
            a: alloc(640)?,
            b: alloc(640)?,
            gate: alloc(1)?,
            logits: alloc(CLASSES)?,
        }))
    }
}

// For every query, the valid keys form one contiguous interval. The right
// endpoint is the end of the *chunk*, not the query's own frame.
pub(super) fn geometry(frames: &[Frame]) -> Vec<f32> {
    let mut values = Vec::with_capacity(frames.len() * 3);
    for f in frames {
        let start = frames.partition_point(|k| k.end < f.end.saturating_sub(61440));
        let limit = frames.partition_point(|k| k.chunk <= f.chunk);
        values.extend([start as f32, limit as f32, f.end as f32]);
    }
    values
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
        // Lower [channel, time] in the exact memory order of Conv1d weights.
        let mut input = vec![0.; padded * 640];
        for i in 0..rows {
            for lag in 0..5.min(2 * i + 1) {
                let offset = (2 * i - lag) * 128;
                for j in 0..128 {
                    input[i * 640 + j * 5 + 4 - lag] = features.mel[offset + j];
                }
            }
        }
        self.input.write(&input);
        self.times.write(&geometry(&frames));
        let cmd = self.model.engine.begin()?;
        let w = &self.model.weights;
        // Matrix multiplication may pad its row count to use SIMD tiles. All
        // cross-frame operations and the final read use only the valid rows.
        let linear = |name: &str, dest: &E::Buffer, src: &E::Buffer, inner, cols, activate| {
            project(
                &cmd,
                dest,
                src,
                &w[&format!("{name}.weight")],
                [padded, inner, cols],
            );
            cmd.op(
                Op::Flash(FlashOp::Bias {
                    rows,
                    width: cols,
                    silu: activate,
                }),
                &[dest, &w[&format!("{name}.bias")]],
            );
        };
        let (mut h, mut n, a, b) = (&self.hidden, &self.norm, &self.a, &self.b);
        linear("input_conv.conv", h, &self.input, 640, 640, false);
        for (i, prompt) in self.prompts.iter().enumerate() {
            let prefix = format!("stages.0.{i}");
            let weight = |key: &str| &w[&format!("{prefix}.{key}")];
            let fc = |key: &str, dst: &E::Buffer, src: &E::Buffer, inner, cols| {
                linear(&format!("{prefix}.{key}"), dst, src, inner, cols, false);
            };
            let norm = |index: usize| {
                cmd.op(
                    Op::Flash(FlashOp::Layer { rows }),
                    &[
                        n,
                        h,
                        weight(&format!("norms.{index}.weight")),
                        weight(&format!("norms.{index}.bias")),
                    ],
                );
            };
            let ff = |branch: usize| {
                linear(
                    &format!("{prefix}.ff{branch}.0"),
                    &self.wide,
                    n,
                    640,
                    2560,
                    true,
                );
                fc(&format!("ff{branch}.3"), a, &self.wide, 2560, 640);
                cmd.op(Op::Flash(FlashOp::HalfAdd { rows }), &[h, a]);
            };
            norm(0);
            ff(1);
            norm(1);
            fc("qkv", &self.qkv, n, 640, 1920);
            fc("read_query", a, n, 640, 384);
            cmd.op(
                Op::Flash(FlashOp::Condition {
                    rows,
                    tokens: self.tokens,
                }),
                &[&self.condition, a, &prompt.key, &prompt.value],
            );
            fc("gamma", a, &self.condition, 384, 640);
            fc("beta", b, &self.condition, 384, 640);
            cmd.op(Op::Flash(FlashOp::Modulate { rows }), &[&self.qkv, a, b]);
            cmd.op(
                Op::Flash(FlashOp::Attention { rows }),
                &[a, &self.qkv, &self.times, weight("relative_slope")],
            );
            fc("out", b, a, 640, 640);
            project(
                &cmd,
                &self.gate,
                &self.condition,
                weight("gate.weight"),
                [padded, 384, 1],
            );
            cmd.op(
                Op::Flash(FlashOp::Gate { rows }),
                &[h, b, &self.gate, weight("gate.bias")],
            );
            norm(2);
            fc("point_in", &self.wide, n, 640, 1280);
            cmd.op(Op::Flash(FlashOp::Glu { rows }), &[a, &self.wide]);
            cmd.op(
                Op::Flash(FlashOp::Depth { rows }),
                &[
                    b,
                    a,
                    weight("depthwise.conv.weight"),
                    weight("depthwise.conv.bias"),
                ],
            );
            fc("point_out", a, b, 640, 640);
            cmd.op(Op::Add { count: rows * 640 }, &[h, a]);
            norm(3);
            ff(2);
            norm(4);
            // Both allocations have the same capacity. The encoder retains
            // the buffers until the batch completes.
            std::mem::swap(&mut h, &mut n);
        }
        linear("ctc", &self.logits, h, 640, CLASSES, false);
        let timing = cmd.finish()?;
        let values = self.logits.read(first * CLASSES..rows * CLASSES);
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "non-finite Flash logits"
        );
        Ok((values, timing))
    }
}
