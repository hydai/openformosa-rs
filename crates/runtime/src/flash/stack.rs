//! Shared BlackBear acoustic stage. Only streaming sessions retain per-layer history.
use super::{Frame, ops::FlashOp};
use crate::ops::{Encoder, Engine, Op, Storage};
use anyhow::{Result, ensure};
use std::{collections::HashMap, rc::Rc};

struct History<B> {
    qkv: B,
    conv: B,
}
// Only immutable projections may outlive a session. Incremental K/V and
// convolution history always belong to the individual BlackBear stage.
pub(super) struct Projection<B> {
    stage: usize,
    tokens: usize,
    layers: Vec<Prompt<B>>,
}
struct Prompt<B> {
    key: B,
    value: B,
}

pub(crate) struct Stage<B> {
    stage: usize,
    max_rows: usize,
    batch: usize,
    tile: usize,
    projection: Rc<Projection<B>>,
    history: Vec<History<B>>,
    input: B,
    times: B,
    hidden: B,
    norm: B,
    wide: B,
    qkv: B,
    condition: B,
    a: B,
    b: B,
    gate: B,
}

pub(crate) fn project<B>(
    cmd: &impl Encoder<B>,
    out: &B,
    x: &B,
    weight: &B,
    [rows, inner, cols]: [usize; 3],
) {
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

// For every query, the valid keys form one contiguous interval. The right
// endpoint is the end of the *chunk*, not the query's own frame.
pub(crate) fn geometry(frames: &[Frame], window: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(frames.len() * 3);
    for f in frames {
        let start = frames.partition_point(|k| k.end < f.end.saturating_sub(window));
        let limit = frames.partition_point(|k| k.chunk <= f.chunk);
        values.extend([start as f32, limit as f32, f.end as f32]);
    }
    values
}

impl<B: Storage> Projection<B> {
    pub(super) fn new<E: Engine<Buffer = B>>(
        engine: &E,
        weights: &HashMap<String, B>,
        input: &B,
        tokens: usize,
        stage: usize,
    ) -> Result<Self> {
        let blocks = [4, 6, 8][stage];
        let padded = tokens.next_multiple_of(16);
        let mut prompts = Vec::new();
        // Instruction keys and values are fixed by language and layer.
        let cmd = engine.begin()?;
        for i in 0..blocks {
            let prompt = Prompt {
                key: engine.zeros(padded * 384)?,
                value: engine.zeros(padded * 384)?,
            };
            for (name, dest) in [("key", &prompt.key), ("value", &prompt.value)] {
                let base = format!("stages.{stage}.{i}.read_{name}");
                project(
                    &cmd,
                    dest,
                    input,
                    &weights[&format!("{base}.weight")],
                    [padded, 384, 384],
                );
                cmd.op(
                    Op::Flash(FlashOp::Bias {
                        rows: tokens,
                        width: 384,
                        silu: false,
                    }),
                    &[dest, &weights[&format!("{base}.bias")]],
                );
            }
            prompts.push(prompt);
        }
        cmd.finish()?;
        Ok(Self {
            stage,
            tokens,
            layers: prompts,
        })
    }
}

impl<B: Storage> Stage<B> {
    pub(crate) fn new<E: Engine<Buffer = B>>(
        engine: &E,
        weights: &HashMap<String, B>,
        input: &B,
        tokens: usize,
        stage: usize,
        max_rows: usize,
        incremental: bool,
    ) -> Result<Self> {
        let projection = Projection::new(engine, weights, input, tokens, stage)?;
        Self::allocate(engine, Rc::new(projection), max_rows, incremental)
    }

    pub(super) fn allocate<E: Engine<Buffer = B>>(
        engine: &E,
        projection: Rc<Projection<B>>,
        max_rows: usize,
        incremental: bool,
    ) -> Result<Self> {
        let stage = projection.stage;
        let width = if stage == 0 { 128 } else { 640 };
        let tile = if incremental && stage == 0 {
            engine.prefill_tile().max(16)
        } else {
            16
        };
        let batch = if incremental {
            48usize.next_multiple_of(tile)
        } else {
            max_rows.next_multiple_of(16)
        };
        let mut history = Vec::new();
        if incremental {
            for _ in &projection.layers {
                history.push(History {
                    qkv: engine.zeros(max_rows * 1920)?,
                    conv: engine.zeros(max_rows * 640)?,
                });
            }
        }
        let alloc = |width| engine.zeros(batch * width);
        Ok(Self {
            stage,
            batch,
            tile,
            max_rows,
            projection,
            history,
            input: alloc(width * 5)?,
            times: engine.zeros(max_rows * 3)?,
            hidden: alloc(640)?,
            norm: alloc(640)?,
            wide: alloc(2560)?,
            qkv: alloc(1920)?,
            condition: alloc(384)?,
            a: alloc(640)?,
            b: alloc(640)?,
            gate: alloc(1)?,
        })
    }

    pub(super) fn bind_flash(&mut self, projection: Rc<Projection<B>>) {
        debug_assert!(self.stage == 0 && projection.stage == 0 && self.history.is_empty());
        self.projection = projection;
    }

    /// Source and frame arrays include the complete prefix. Only new stride-2
    /// rows are projected. All three stages have an even number of blocks.
    pub(crate) fn run(
        &mut self,
        cmd: &impl Encoder<B>,
        w: &HashMap<String, B>,
        source: &[f32],
        frames: &[Frame],
        past: usize,
    ) -> Result<&B> {
        let width = if self.stage == 0 { 128 } else { 640 };
        ensure!(
            past < frames.len()
                && frames.len() <= self.max_rows
                && (past == 0 || !self.history.is_empty())
                && source.len().is_multiple_of(width)
                && (source.len() / width).div_ceil(2) == frames.len(),
            "acoustic stage shape"
        );
        let rows = frames.len() - past;
        let padded = rows.next_multiple_of(self.tile);
        ensure!(padded <= self.batch, "acoustic batch too large");
        let mut input = vec![0.; padded * width * 5];
        for i in past..frames.len() {
            for lag in 0..5.min(2 * i + 1) {
                let offset = (2 * i - lag) * width;
                for j in 0..width {
                    input[((i - past) * width + j) * 5 + 4 - lag] = source[offset + j];
                }
            }
        }
        self.input.write(&input);
        let window = [61440, 245760, 983040][self.stage];
        self.times.write(&geometry(frames, window));
        let linear = |name: &str, dest: &B, src: &B, inner, cols, activate| {
            project(
                cmd,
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
        let conv = match self.stage {
            0 => "input_conv.conv",
            1 => "down.0.conv",
            _ => "down.1.conv",
        };
        linear(conv, h, &self.input, width * 5, 640, false);
        for (i, prompt) in self.projection.layers.iter().enumerate() {
            let prefix = format!("stages.{}.{i}", self.stage);
            let weight = |key: &str| &w[&format!("{prefix}.{key}")];
            let fc = |key: &str, dst: &B, src: &B, inner, cols| {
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
                    tokens: self.projection.tokens,
                }),
                &[&self.condition, a, &prompt.key, &prompt.value],
            );
            fc("gamma", a, &self.condition, 384, 640);
            fc("beta", b, &self.condition, 384, 640);
            cmd.op(Op::Flash(FlashOp::Modulate { rows }), &[&self.qkv, a, b]);
            let cache = |dst: &B, src: &B, width| {
                cmd.op(
                    Op::Flash(FlashOp::Append {
                        offset: past * width,
                        count: rows * width,
                    }),
                    &[dst, src],
                );
            };
            let qkv = if let Some(history) = self.history.get(i) {
                cache(&history.qkv, &self.qkv, 1920);
                &history.qkv
            } else {
                &self.qkv
            };
            cmd.op(
                Op::Flash(FlashOp::Attention { rows, past }),
                &[a, qkv, &self.times, weight("relative_slope")],
            );
            fc("out", b, a, 640, 640);
            project(
                cmd,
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
            let conv = if let Some(history) = self.history.get(i) {
                cache(&history.conv, a, 640);
                &history.conv
            } else {
                a
            };
            cmd.op(
                Op::Flash(FlashOp::Depth { rows, past }),
                &[
                    b,
                    conv,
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

        Ok(h)
    }
}
