//! The residual acoustic LM keeps a causal cache. Local encoder and DiT
//! consume independent non-causal sequences sharing the same projection code.
use super::ops::Primitive;
use crate::{
    Timing,
    ops::{Encoder, Engine, Op, Storage},
};
use anyhow::{Result, ensure};
use std::collections::HashMap;

pub(super) struct Bank<E: Engine> {
    pub engine: E,
    pub weights: HashMap<String, E::Buffer>,
    pub factors: [f32; 64],
}
struct Block<'a, B> {
    q: &'a B,
    k: &'a B,
    v: &'a B,
    o: &'a B,
    n: &'a B,
    post: &'a B,
    gate: &'a B,
    up: &'a B,
    down: &'a B,
    key: B,
    value: B,
}
pub(super) struct Stack<'a, E: Engine> {
    engine: &'a E,
    layers: Vec<Block<'a, E::Buffer>>,
    last: &'a E::Buffer,
    hidden: E::Buffer,
    norm: E::Buffer,
    q: E::Buffer,
    y: E::Buffer,
    gate: E::Buffer,
    up: E::Buffer,
    angle: E::Buffer,
    capacity: usize,
    padded: usize,
    past: usize,
    d: usize,
    ff: usize,
    local: usize,
}

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Residual,
    Local,
    Dit,
}
impl<E: Engine> Bank<E> {
    pub fn stack(&self, kind: Kind, capacity: usize, prompt: usize) -> Result<Stack<'_, E>> {
        let (root, d, ff, count, local) = match kind {
            Kind::Residual => ("residual_lm", 2048, 6144, 8, 0),
            Kind::Local => ("feat_encoder.encoder", 1024, 4096, 12, 5),
            Kind::Dit => ("feat_decoder.estimator.decoder", 1024, 4096, 12, 11),
        };
        let n = if local == 0 {
            prompt
        } else if local == 5 {
            5
        } else {
            22
        };
        let tile = match kind {
            Kind::Dit => self.engine.dit_tile(),
            Kind::Local | Kind::Residual => self.engine.prefill_tile(),
        };
        let padded = n.next_multiple_of(tile);
        let zeros = |n| self.engine.zeros(n);
        let mut layers = Vec::new();
        let slots = if local == 0 {
            capacity.max(padded)
        } else {
            padded
        };
        for i in 0..count {
            let w = |key: &str| &self.weights[&format!("{root}.layers.{i}.{key}.weight")];
            layers.push(Block {
                q: w("self_attn.q_proj"),
                k: w("self_attn.k_proj"),
                v: w("self_attn.v_proj"),
                o: w("self_attn.o_proj"),
                n: w("input_layernorm"),
                post: w("post_attention_layernorm"),
                gate: w("mlp.gate_proj"),
                up: w("mlp.up_proj"),
                down: w("mlp.down_proj"),
                key: zeros(slots * 256)?,
                value: zeros(slots * 256)?,
            });
        }
        let mut angle = vec![0.; local.max(1) * 128];
        for row in 0..local {
            for (j, factor) in self.factors.iter().enumerate() {
                let f = 10000f32.powf(j as f32 / 64.).recip();
                let (s, c) = (row as f32 * factor.recip() * f).sin_cos();
                angle[row * 128 + j] = c;
                angle[row * 128 + j + 64] = s;
            }
        }
        Ok(Stack {
            engine: &self.engine,
            layers,
            last: &self.weights[&format!("{root}.norm.weight")],
            hidden: zeros(padded * d)?,
            norm: zeros(padded * d)?,
            q: zeros(padded * 2048)?,
            y: zeros(padded * 2048)?,
            gate: zeros(padded * ff)?,
            up: zeros(padded * ff)?,
            angle: self.engine.upload(angle)?,
            capacity,
            padded,
            past: 0,
            d,
            ff,
            local,
        })
    }
}

impl<E: Engine> Stack<'_, E> {
    pub fn forward(&mut self, x: &[f32]) -> Result<(Vec<f32>, Timing)> {
        let d = self.d;
        let n = x.len() / d;
        ensure!(
            x.len() == n * d && n > 0 && n <= self.padded,
            "unexpected acoustic input shape"
        );
        let causal = self.local == 0;
        ensure!(
            if causal {
                self.past + n <= self.capacity && (self.past == 0 || n == 1)
            } else {
                n.is_multiple_of(self.local)
            },
            "acoustic cache limit"
        );
        self.hidden.write(x);
        let cmd = self.engine.begin()?;
        let rows = if n == 1 { 1 } else { self.padded };
        let h = &self.hidden;
        let rms = |src: &E::Buffer, w: &E::Buffer| {
            cmd.op(Op::Magpie(Primitive::Rms(n, d)), &[&self.norm, src, w])
        };
        let linear = |out: &E::Buffer, input: &E::Buffer, w: &E::Buffer, inner, cols, offset| {
            cmd.op(
                Op::Linear {
                    rows,
                    inner,
                    cols,
                    offset,
                },
                &[out, input, w],
            );
        };
        for l in &self.layers {
            rms(h, l.n);
            linear(&self.q, &self.norm, l.q, d, 2048, 0);
            linear(&l.key, &self.norm, l.k, d, 256, self.past * 256);
            linear(&l.value, &self.norm, l.v, d, 256, self.past * 256);
            let op = if causal {
                Op::Attention {
                    rows: n,
                    past: self.past,
                }
            } else {
                cmd.op(
                    Op::Magpie(Primitive::Rope(n, 16, self.local)),
                    &[&self.q, &self.angle],
                );
                cmd.op(
                    Op::Magpie(Primitive::Rope(n, 2, self.local)),
                    &[&l.key, &self.angle],
                );
                Op::Magpie(Primitive::Local(n, self.local))
            };
            cmd.op(op, &[&self.y, &self.q, &l.key, &l.value]);
            linear(&self.norm, &self.y, l.o, 2048, d, 0);
            cmd.op(Op::Add { count: n * d }, &[h, &self.norm]);
            rms(h, l.post);
            linear(&self.gate, &self.norm, l.gate, d, self.ff, 0);
            linear(&self.up, &self.norm, l.up, d, self.ff, 0);
            cmd.op(Op::Swiglu { count: n * self.ff }, &[&self.gate, &self.up]);
            linear(&self.norm, &self.gate, l.down, self.ff, d, 0);
            cmd.op(Op::Add { count: n * d }, &[h, &self.norm]);
        }
        rms(h, self.last);
        let t = cmd.finish()?;
        if causal {
            self.past += n;
        }
        Ok((self.norm.read(0..n * d), t))
    }
}
