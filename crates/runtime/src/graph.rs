//! Fixed Barbet graph. Both engines use exactly the same layer and cache layout.
use crate::{Artifact, HIDDEN, LAYERS, VOCAB, ops::*};
use anyhow::Result;
use std::collections::{BTreeMap, HashMap};

pub(crate) struct Graph<E: Engine> {
    engine: E,
    weights: HashMap<String, E::Buffer>,
}

enum Cache<B> {
    Attention { key: B, value: B },
    Mamba { conv: B, ssm: B },
}

struct Work<'a, E: Engine> {
    model: &'a Graph<E>,
    layers: Vec<Cache<E::Buffer>>,
    watch: BTreeMap<usize, E::Buffer>,
    ids: E::Buffer,
    angles: E::Buffer,
    hidden: E::Buffer,
    norm: E::Buffer,
    projected: E::Buffer,
    // Large temporary projections are shared by attention, Mamba and the MLP.
    gate: E::Buffer,
    up: E::Buffer,
    b: E::Buffer,
    c: E::Buffer,
    dt: E::Buffer,
    logits: E::Buffer,
}

pub type Checkpoint = BTreeMap<String, Vec<f32>>;

pub(crate) trait Forward {
    fn step(&mut self, ids: &[u32], past: usize, output: bool) -> Result<(Vec<f32>, Timing)>;
    fn checkpoint(&self, seen: usize) -> Checkpoint;
    fn reset(&mut self);
}

pub(crate) trait Network {
    fn allocate(&self, capacity: usize, chunk: usize) -> Result<Box<dyn Forward + '_>>;
}

impl<E: Engine> Graph<E> {
    pub(crate) fn new(engine: E, artifact: &Artifact) -> Result<Self> {
        let mut weights = HashMap::new();
        for (name, values) in artifact.tensors() {
            weights.insert(name.to_string(), engine.upload(values)?);
        }
        Ok(Self { engine, weights })
    }
}

impl<E: Engine> Network for Graph<E> {
    fn allocate(&self, capacity: usize, chunk: usize) -> Result<Box<dyn Forward + '_>> {
        let zeros = |n| self.engine.zeros(n);
        let mut layers = Vec::new();
        for i in 0..LAYERS {
            layers.push(if i % 4 == 3 {
                Cache::Mamba {
                    conv: zeros(3328 * 4)?,
                    ssm: zeros(3072 * 64)?,
                }
            } else {
                Cache::Attention {
                    key: zeros(capacity * 256)?,
                    value: zeros(capacity * 256)?,
                }
            });
        }
        let mut watch = BTreeMap::new();
        for i in [0, 3, 28] {
            watch.insert(i, zeros(HIDDEN)?);
        }
        Ok(Box::new(Work {
            model: self,
            layers,
            watch,
            ids: zeros(chunk)?,
            angles: zeros(chunk * 128)?,
            hidden: zeros(chunk * HIDDEN)?,
            norm: zeros(chunk * 3072)?,
            projected: zeros((chunk * 2048).max(attention_scratch(capacity)))?,
            gate: zeros(chunk * 5120)?,
            up: zeros(chunk * 5120)?,
            b: zeros(chunk * 128)?,
            c: zeros(chunk * 128)?,
            dt: zeros(chunk * 24)?,
            logits: zeros(VOCAB)?,
        }))
    }
}

pub(crate) fn attention_scratch(capacity: usize) -> usize {
    16 * capacity.div_ceil(32) * 132
}

fn angles(past: usize, rows: usize) -> Vec<f32> {
    let mut result = vec![0.; rows * 128];
    for i in 0..64 {
        let freq = 1. / 10_000_000f32.powf(i as f32 / 64.);
        for t in 0..rows {
            let (sin, cos) = ((past + t) as f32 * freq).sin_cos();
            result[t * 128 + i] = cos;
            result[t * 128 + i + 64] = sin;
        }
    }
    result
}

impl<E: Engine> Forward for Work<'_, E> {
    fn step(&mut self, ids: &[u32], past: usize, output: bool) -> Result<(Vec<f32>, Timing)> {
        let rows = ids.len();
        self.ids
            .write(&ids.iter().map(|id| *id as f32).collect::<Vec<_>>());
        self.angles.write(&angles(past, rows));
        let cmd = self.model.engine.begin()?;
        let weights = &self.model.weights;
        let embed = &weights["model.embed_tokens.weight"];
        let (h, n, tmp, x, z) = (
            &self.hidden,
            &self.norm,
            &self.projected,
            &self.gate,
            &self.up,
        );
        cmd.op(Op::Embed { rows }, &[h, embed, &self.ids]);
        let last = (rows - 1) * HIDDEN;
        for (i, cache) in self.layers.iter().enumerate() {
            let w = |name: &str| &weights[&format!("model.layers.{i}.{name}")];
            let mix = |name: &str| w(&format!("mixer.{name}"));
            let project = |dest: &E::Buffer, name: &str, cols, offset| {
                cmd.op(
                    Op::Linear {
                        rows,
                        inner: HIDDEN,
                        cols,
                        offset,
                    },
                    &[dest, n, w(name)],
                );
            };
            let linear = |dest: &E::Buffer, src: &E::Buffer, weight: &E::Buffer, inner| {
                cmd.op(
                    Op::Linear {
                        rows,
                        inner,
                        cols: HIDDEN,
                        offset: 0,
                    },
                    &[dest, src, weight],
                );
            };
            cmd.op(
                Op::Norm {
                    rows,
                    groups: 1,
                    offset: 0,
                },
                &[n, h, w("input_layernorm.weight")],
            );
            match cache {
                Cache::Attention { key, value } => {
                    project(x, "mixer.q_proj.weight", 2048, 0);
                    project(key, "mixer.k_proj.weight", 256, past * 256);
                    project(value, "mixer.v_proj.weight", 256, past * 256);
                    cmd.op(
                        Op::Rotary {
                            rows,
                            heads: 16,
                            offset: 0,
                        },
                        &[x, mix("q_norm.weight"), &self.angles],
                    );
                    cmd.op(
                        Op::Rotary {
                            rows,
                            heads: 2,
                            offset: past * 256,
                        },
                        &[key, mix("k_norm.weight"), &self.angles],
                    );
                    cmd.op(Op::Attention { rows, past }, &[z, x, key, value, tmp]);
                    linear(tmp, z, mix("o_proj.weight"), 2048);
                }
                Cache::Mamba { conv, ssm } => {
                    project(z, "mixer.in_proj_z.weight", 3072, 0);
                    project(&self.dt, "mixer.in_proj_dt.weight", 24, 0);
                    for (name, dest, width, channel) in [
                        ("x", x, 3072, 0),
                        ("b", &self.b, 128, 3072),
                        ("c", &self.c, 128, 3200),
                    ] {
                        project(dest, &format!("mixer.in_proj_{name}.weight"), width, 0);
                        cmd.op(
                            Op::Conv {
                                rows,
                                width,
                                channel,
                            },
                            &[
                                dest,
                                conv,
                                mix(&format!("conv_{name}.weight")),
                                mix(&format!("conv_{name}.bias")),
                            ],
                        );
                    }
                    cmd.op(
                        Op::Scan { rows },
                        &[
                            x,
                            ssm,
                            &self.b,
                            &self.c,
                            &self.dt,
                            z,
                            mix("A_log"),
                            mix("D"),
                            mix("dt_bias"),
                        ],
                    );
                    cmd.op(
                        Op::Norm {
                            rows,
                            groups: 2,
                            offset: 0,
                        },
                        &[n, x, mix("norm.weight")],
                    );
                    linear(tmp, n, mix("out_proj.weight"), 3072);
                }
            }
            cmd.op(
                Op::Add {
                    count: rows * HIDDEN,
                },
                &[h, tmp],
            );
            cmd.op(
                Op::Norm {
                    rows,
                    groups: 1,
                    offset: 0,
                },
                &[n, h, w("post_attention_layernorm.weight")],
            );
            project(x, "mlp.gate_proj.weight", 5120, 0);
            project(z, "mlp.up_proj.weight", 5120, 0);
            cmd.op(Op::Swiglu { count: rows * 5120 }, &[x, z]);
            linear(tmp, x, w("mlp.down_proj.weight"), 5120);
            cmd.op(
                Op::Add {
                    count: rows * HIDDEN,
                },
                &[h, tmp],
            );
            if output && let Some(dest) = self.watch.get(&i) {
                cmd.op(Op::Last { offset: last }, &[dest, h]);
            }
        }
        if output {
            cmd.op(
                Op::Norm {
                    rows: 1,
                    groups: 1,
                    offset: last,
                },
                &[n, h, &weights["model.norm.weight"]],
            );
            cmd.op(
                Op::Linear {
                    rows: 1,
                    inner: HIDDEN,
                    cols: VOCAB,
                    offset: 0,
                },
                &[&self.logits, n, embed],
            );
        }
        let timing = cmd.finish()?;
        Ok((
            if output {
                self.logits.read(0..VOCAB)
            } else {
                Vec::new()
            },
            timing,
        ))
    }

    fn checkpoint(&self, seen: usize) -> Checkpoint {
        let mut values = Checkpoint::new();
        for (i, block) in &self.watch {
            values.insert(format!("block_last/{i}"), block.read(0..HIDDEN));
        }
        for (i, cache) in self.layers.iter().enumerate() {
            match cache {
                Cache::Attention { key, value } if i == 0 => {
                    let range = (seen - 1) * 256..seen * 256;
                    values.insert("key_0_last".into(), key.read(range.clone()));
                    values.insert("value_0_last".into(), value.read(range));
                }
                Cache::Mamba { conv, ssm } => {
                    if i == 3 {
                        values.insert("conv_3".into(), conv.read(0..3328 * 4));
                    }
                    values.insert(format!("ssm/{i}"), ssm.read(0..3072 * 64));
                }
                _ => {}
            }
        }
        values
    }

    fn reset(&mut self) {
        // Old KV is unreachable after position resets to zero. Each new row is overwritten.
        for cache in &mut self.layers {
            if let Cache::Mamba { conv, ssm } = cache {
                conv.clear();
                ssm.clear();
            }
        }
    }
}
