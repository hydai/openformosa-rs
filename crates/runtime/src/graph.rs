// Adapts OpenFormosa Barbet to a shared Rust graph with CPU and Metal dispatch. See NOTICE.
//! Fixed Barbet graph. Both engines use exactly the same layer and cache layout.
mod batch;
#[cfg(all(test, target_os = "macos"))]
pub(crate) mod draft;
mod prefix;
#[cfg(all(test, target_os = "macos"))]
pub(crate) mod selection;
use crate::{Artifact, HIDDEN, LAYERS, VOCAB, ops::*};
use anyhow::Result;
pub use batch::DecodeBatch;
use std::{
    collections::{BTreeMap, HashMap},
    time::Instant,
};

pub(crate) fn is_text_matrix(name: &str) -> bool {
    name == "model.embed_tokens.weight"
        || name.ends_with("_proj.weight")
        || name.contains(".mixer.in_proj_")
}

#[test]
fn only_embedding_and_projections_are_matrix_bindings() {
    for name in [
        "model.embed_tokens.weight",
        "layer.self_attn.q_proj.weight",
        "layer.mixer.in_proj_x.weight",
    ] {
        assert!(is_text_matrix(name));
    }
    for name in [
        "model.norm.weight",
        "layer.mixer.D",
        "layer.mixer.conv1d.weight",
        "layer.mixer.in_proj.bias",
    ] {
        assert!(!is_text_matrix(name));
    }
    assert!(cpu::MixedCpu.upload_bf16_matrix(&[0; 4]).is_err());
}

/// Host-side intervals. Index and hash are part of artifact loading. The
/// remaining intervals are disjoint parts of V2 text graph construction.
#[derive(Default, Debug, serde::Serialize)]
pub struct TextUpload {
    pub index_ns: u128,
    pub weight_hash_ns: u128,
    pub matrices: usize,
    pub matrix_bytes: usize,
    pub direct_matrices: usize,
    pub matrix_fp32_bytes: usize,
    pub matrix_expand_ns: u128,
    pub matrix_upload_ns: u128,
    pub other_tensors: usize,
    pub other_expand_ns: u128,
    pub other_upload_ns: u128,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    CausalLm,
    // 28 blocks, sliding attention, speaker and acoustic feedback embeddings.
    V1,
    // 29 blocks, full attention, all normalized text rows.
    V2Encoder,
}

pub(crate) struct Graph<E: Engine> {
    engine: E,
    mode: Mode,
    weights: HashMap<String, E::Buffer>,
}

enum Cache<B> {
    Attention { key: B, value: B },
    Mamba { conv: B, ssm: B },
}

struct Work<'a, E: Engine> {
    model: &'a Graph<E>,
    layers: Vec<Cache<E::Buffer>>,
    prefix: Option<prefix::Prefix<E::Buffer>>,
    capacity: usize,
    chunk: usize,
    watch: BTreeMap<usize, E::Buffer>,
    #[cfg(test)]
    inspect: bool,
    snapshots: BTreeMap<String, (E::Buffer, usize)>,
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

pub(crate) enum Input<'a> {
    Ids(&'a [u32]),
    Embeddings(&'a [f32]),
}

pub(crate) trait Forward {
    fn step(&mut self, input: Input<'_>, past: usize, output: bool) -> Result<(Vec<f32>, Timing)> {
        self.step_with_window(input, past, output, None)
    }
    fn step_with_window(
        &mut self,
        input: Input<'_>,
        past: usize,
        output: bool,
        window: WindowSink<'_>,
    ) -> Result<(Vec<f32>, Timing)>;
    fn checkpoint(&self, seen: usize) -> Checkpoint;
    fn audio_prefix(&mut self, input: &[f32], suffix: usize) -> Result<Option<usize>>;
    #[cfg(all(test, target_os = "macos"))]
    fn state_bits(&self, rows: usize, saved: bool) -> Vec<Vec<u32>>;
    #[cfg(test)]
    fn inspect_blocks(&mut self);
    fn reset(&mut self);
}

pub(crate) trait Network {
    fn decode_batch(&self, width: usize) -> Result<Box<dyn DecodeBatch + '_>>;
    fn allocate(&self, capacity: usize, chunk: usize) -> Result<Box<dyn Forward + '_>>;
}

impl<E: Engine> Graph<E> {
    pub(crate) fn new(engine: E, artifact: &Artifact) -> Result<Self> {
        let mut weights = HashMap::new();
        for (name, values) in artifact.tensors() {
            let buffer = if is_text_matrix(name) {
                engine.upload_matrix(values)?
            } else {
                engine.upload(values)?
            };
            weights.insert(name.to_string(), buffer);
        }
        Ok(Self {
            engine,
            weights,
            mode: Mode::CausalLm,
        })
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn mlp_weights(&self) -> impl Iterator<Item = &E::Buffer> {
        (0..LAYERS).flat_map(|layer| {
            ["gate", "up", "down"]
                .map(|name| &self.weights[&format!("model.layers.{layer}.mlp.{name}_proj.weight")])
        })
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn mamba_weights(&self) -> impl Iterator<Item = &E::Buffer> {
        (3..LAYERS).step_by(4).flat_map(|layer| {
            // Match encode's binding order. B, C and dt remain FP32.
            ["in_proj_z", "in_proj_x", "out_proj"]
                .map(|name| &self.weights[&format!("model.layers.{layer}.mixer.{name}.weight")])
        })
    }

    pub(crate) fn frozen_text(
        engine: E,
        artifact: &Artifact,
        direct: bool,
    ) -> Result<(Self, TextUpload)> {
        let mut stats = TextUpload {
            index_ns: artifact.index_ns,
            weight_hash_ns: artifact.weight_hash_ns,
            ..TextUpload::default()
        };
        let mut weights = HashMap::new();
        for (name, tensor) in artifact.tensor_views() {
            let matrix = is_text_matrix(name);
            let buffer = if matrix && direct {
                let bytes = tensor.bf16_matrix()?;
                let start = Instant::now();
                let buf = engine.upload_bf16_matrix(bytes)?;
                stats.matrix_upload_ns += start.elapsed().as_nanos();
                stats.matrices += 1;
                stats.matrix_bytes += bytes.len();
                stats.direct_matrices += 1;
                buf
            } else {
                let start = Instant::now();
                let values = tensor.expand();
                let expand = start.elapsed().as_nanos();
                if matrix {
                    stats.matrices += 1;
                    stats.matrix_bytes += tensor.bf16_matrix()?.len();
                    stats.matrix_fp32_bytes += std::mem::size_of_val(values.as_slice());
                    stats.matrix_expand_ns += expand;
                    let start = Instant::now();
                    let buf = engine.upload_matrix(values)?;
                    stats.matrix_upload_ns += start.elapsed().as_nanos();
                    buf
                } else {
                    stats.other_tensors += 1;
                    stats.other_expand_ns += expand;
                    let start = Instant::now();
                    let buf = engine.upload(values)?;
                    stats.other_upload_ns += start.elapsed().as_nanos();
                    buf
                }
            };
            weights.insert(name.to_string(), buffer);
        }
        Ok((
            Self {
                engine,
                weights,
                mode: Mode::V2Encoder,
            },
            stats,
        ))
    }

    /// V1 consumes every hidden row after the 28th block. Its embedding
    /// table stays CPU-side to allow substitution of the speaker slot.
    pub(crate) fn semantic(engine: E, weights: HashMap<String, E::Buffer>) -> Self {
        Self {
            engine,
            weights,
            mode: Mode::V1,
        }
    }
}

#[cfg(target_os = "macos")]
impl Graph<metal::Metal> {
    pub(crate) fn pack_int8(&self) -> Result<()> {
        self.engine.pack_int8(self.mlp_weights())
    }

    #[cfg(any(test, feature = "blackbear-validation"))]
    pub(crate) fn pack_half_head(&self) -> Result<()> {
        self.engine
            .pack_half_head(&self.weights["model.embed_tokens.weight"])
    }

    #[cfg(any(test, feature = "blackbear-validation"))]
    pub(crate) fn pack_half_attention(&self) -> Result<()> {
        let weights = (0..LAYERS)
            .filter(|layer| layer % 4 != 3)
            .flat_map(|layer| {
                ["q", "k", "v", "o"].map(|name| {
                    &self.weights[&format!("model.layers.{layer}.mixer.{name}_proj.weight")]
                })
            });
        self.engine.pack_half_attention(weights)
    }

    #[cfg(test)]
    pub(crate) fn trace_head(&mut self) -> std::rc::Rc<metal::HeadProbe> {
        metal::HeadProbe::attach(&mut self.engine)
    }
}

impl<E: Engine> Network for Graph<E> {
    fn allocate(&self, capacity: usize, chunk: usize) -> Result<Box<dyn Forward + '_>> {
        Ok(Box::new(self.workspace(capacity, chunk)?))
    }

    fn decode_batch(&self, width: usize) -> Result<Box<dyn DecodeBatch + '_>> {
        batch::create(self, width)
    }
}

impl<E: Engine> Graph<E> {
    fn workspace(&self, capacity: usize, chunk: usize) -> Result<Work<'_, E>> {
        let zeros = |n| self.engine.zeros(n);
        let mut layers = Vec::new();
        let depth = if self.mode == Mode::V1 { 28 } else { LAYERS };
        for i in 0..depth {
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
        Ok(Work {
            model: self,
            capacity,
            chunk,
            layers,
            prefix: None,
            watch,
            #[cfg(test)]
            inspect: false,
            snapshots: BTreeMap::new(),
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
        })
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
    #[cfg(all(test, target_os = "macos"))]
    fn state_bits(&self, rows: usize, saved: bool) -> Vec<Vec<u32>> {
        let bits = |b: &E::Buffer, len| b.read(0..len).into_iter().map(f32::to_bits).collect();
        let mut out = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            match layer {
                Cache::Attention { key, value } => {
                    out.push(bits(key, rows * 256));
                    out.push(bits(value, rows * 256));
                }
                Cache::Mamba { conv, ssm } => {
                    let (conv, ssm) = if saved {
                        let cache = self.prefix.as_ref().unwrap();
                        (&cache.states[i / 4].0, &cache.states[i / 4].1)
                    } else {
                        (conv, ssm)
                    };
                    out.push(bits(conv, 3328 * 4));
                    out.push(bits(ssm, 3072 * 64));
                }
            }
        }
        out
    }

    fn audio_prefix(&mut self, input: &[f32], suffix: usize) -> Result<Option<usize>> {
        if self.prefix.is_none() {
            self.prefix = Some(prefix::Prefix::new(&self.model.engine)?);
        }
        Ok(self
            .prefix
            .as_mut()
            .unwrap()
            .prepare(input, suffix, self.chunk))
    }

    #[cfg(test)]
    fn inspect_blocks(&mut self) {
        self.inspect = true;
    }
    fn step_with_window(
        &mut self,
        input: Input<'_>,
        past: usize,
        output: bool,
        window: WindowSink<'_>,
    ) -> Result<(Vec<f32>, Timing)> {
        self.run(input, past, output, window, &[])
    }

    fn checkpoint(&self, seen: usize) -> Checkpoint {
        if self.model.mode == Mode::V2Encoder {
            return self
                .snapshots
                .iter()
                .map(|(k, (buf, size))| (k.clone(), buf.read(0..*size)))
                .collect();
        }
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
        if let Some(prefix) = &mut self.prefix {
            prefix.clear();
        }
        // Old KV is unreachable after position resets to zero. Each new row is overwritten.
        for cache in &mut self.layers {
            if let Cache::Mamba { conv, ssm } = cache {
                conv.clear();
                ssm.clear();
            }
        }
    }
}

impl<'m, E: Engine> Work<'m, E> {
    // Normal input rows are positions of one sequence. In decode mode each
    // row is one token from a separate sequence with its own position/state.
    fn run(
        &mut self,
        input: Input<'_>,
        past: usize,
        output: bool,
        window: WindowSink<'_>,
        lanes: &[&batch::Lane<'_, E>],
    ) -> Result<(Vec<f32>, Timing)> {
        let rows = match input {
            Input::Ids(ids) => {
                self.ids
                    .write(&ids.iter().map(|id| *id as f32).collect::<Vec<_>>());
                ids.len()
            }
            Input::Embeddings(values) => {
                self.hidden.write(values);
                values.len() / HIDDEN
            }
        };
        let packed = !lanes.is_empty();
        if packed {
            self.angles.write(
                &lanes
                    .iter()
                    .flat_map(|lane| angles(lane.position, 1))
                    .collect::<Vec<_>>(),
            );
        } else {
            self.angles.write(&angles(past, rows));
        }
        let cmd = self.encode(
            rows,
            matches!(input, Input::Ids(_)),
            past,
            output,
            lanes,
            #[cfg(all(test, target_os = "macos"))]
            None,
        )?;
        if self.model.mode != Mode::CausalLm {
            let timing = cmd.finish_with_window(window)?;
            return Ok((self.norm.read(0..rows * HIDDEN), timing));
        }
        let heads = if packed { rows } else { 1 };
        let read = || {
            if output {
                self.logits.read(0..heads * VOCAB)
            } else {
                Vec::new()
            }
        };
        #[cfg(test)]
        if let Some(slot) = window {
            let timing = cmd.finish_with_window(Some(slot))?;
            let start = Instant::now();
            let scores = read();
            if let Some(window) = slot {
                window.read_ms = start.elapsed().as_secs_f64() * 1e3;
            }
            return Ok((scores, timing));
        }
        let timing = cmd.finish()?;
        Ok((read(), timing))
    }

    // Encoding binds buffers only. Host writes to the input and angle
    // buffers must be complete before submission, never while in flight.
    fn encode(
        &mut self,
        rows: usize,
        from_ids: bool,
        past: usize,
        output: bool,
        lanes: &[&batch::Lane<'_, E>],
        #[cfg(all(test, target_os = "macos"))] draft: Option<&prefix::Prefix<E::Buffer>>,
    ) -> Result<E::Commands<'m>> {
        let packed = !lanes.is_empty();
        // Consume this instruction once. Token decoding must never advance
        // the checkpoint, even on the first token following a prefill.
        let fork = self.prefix.as_mut().and_then(|prefix| {
            let cut = std::mem::take(&mut prefix.cut);
            (cut > 0).then_some((cut, &prefix.states))
        });
        if let Some((cut, _)) = fork {
            anyhow::ensure!(!packed && !from_ids && cut < rows, "invalid caption prefix");
        }
        let dense = |rows, inner, cols, offset| {
            if packed {
                debug_assert_eq!(offset, 0);
                Op::DecodeLinear { rows, inner, cols }
            } else {
                Op::Linear {
                    rows,
                    inner,
                    cols,
                    offset,
                }
            }
        };
        let cmd = self.model.engine.begin()?;
        let weights = &self.model.weights;
        let (h, n, tmp, x, z) = (
            &self.hidden,
            &self.norm,
            &self.projected,
            &self.gate,
            &self.up,
        );
        // Optional diagnostic copies stay in the same command buffer. The
        // ordinary text path allocates no intermediate snapshots.
        let trace = output && self.model.mode == Mode::V2Encoder;
        #[cfg(test)]
        let inspect = trace && self.inspect;
        #[cfg(not(test))]
        let inspect = false;
        let mut save = |name: &str, src: &E::Buffer, width: usize| -> Result<()> {
            let count = rows * width;
            let dst = self.model.engine.zeros(count)?;
            cmd.op(Op::Copy { offset: 0, count }, &[&dst, src]);
            self.snapshots.insert(name.to_owned(), (dst, count));
            Ok(())
        };
        if from_ids {
            cmd.op(
                Op::Embed { rows },
                &[h, &weights["model.embed_tokens.weight"], &self.ids],
            );
        }
        #[cfg(all(test, target_os = "macos"))]
        if let Some(backup) = draft {
            anyhow::ensure!(
                from_ids && !packed && (2..=8).contains(&rows) && output,
                "invalid verification layout"
            );
            draft::copy_state(&cmd, &self.layers, backup, false);
            cmd.start_draft()?;
        }
        if trace {
            save("embed", h, HIDDEN)?;
        }
        // A short audio prompt otherwise falls back to GEMV for every row.
        // Pad *only* independent dense projections. Cache entries above the
        // true end are invisible to attention and overwritten on the next step.
        let padded = rows.next_multiple_of(self.model.engine.prefill_tile());
        let matrix_rows = if (!from_ids || self.model.mode == Mode::V2Encoder)
            && (self.model.mode != Mode::V1 || rows > 1)
            && padded <= self.chunk
            && past + padded <= self.capacity
        {
            padded
        } else {
            rows
        };
        let last = (rows - 1) * HIDDEN;
        for (i, cache) in self.layers.iter().enumerate() {
            #[cfg(test)]
            cmd.layer_boundary(i);
            let w = |name: &str| &weights[&format!("model.layers.{i}.{name}")];
            let mix = |name: &str| w(&format!("mixer.{name}"));
            let project = |dest: &E::Buffer, name: &str, cols, offset| {
                cmd.op(
                    dense(matrix_rows, HIDDEN, cols, offset),
                    &[dest, n, w(name)],
                );
            };
            let linear = |dest: &E::Buffer, src: &E::Buffer, weight: &E::Buffer, inner| {
                cmd.op(dense(matrix_rows, inner, HIDDEN, 0), &[dest, src, weight]);
            };
            cmd.op(
                Op::Norm {
                    rows,
                    groups: 1,
                    offset: 0,
                },
                &[n, h, w("input_layernorm.weight")],
            );
            let detail = inspect || (trace && matches!(i, 0 | 3));
            if detail {
                save(&format!("norm{i}"), n, HIDDEN)?;
            }
            match cache {
                Cache::Attention { key, value } => {
                    project(x, "mixer.q_proj.weight", 2048, 0);
                    project(key, "mixer.k_proj.weight", 256, past * 256);
                    project(value, "mixer.v_proj.weight", 256, past * 256);
                    if inspect {
                        save(&format!("q{i}"), x, 2048)?;
                        save(&format!("k{i}"), key, 256)?;
                        save(&format!("v{i}"), value, 256)?;
                    } else if detail {
                        save("q", x, 2048)?;
                        save("k", key, 256)?;
                        save("v", value, 256)?;
                    }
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
                    if inspect {
                        save(&format!("rotq{i}"), x, 2048)?;
                        save(&format!("rotk{i}"), key, 256)?;
                    }
                    if packed {
                        for (row, lane) in lanes.iter().enumerate() {
                            lane.attend(&cmd, i, row, [x, key, value], z);
                        }
                    } else if self.model.mode == Mode::V1 && i % 4 != 0 {
                        cmd.op(
                            Op::Magpie(crate::bluemagpie::ops::Primitive::Window(rows, past, 8192)),
                            &[z, x, key, value],
                        );
                    } else {
                        cmd.op(Op::Attention { rows, past }, &[z, x, key, value, tmp]);
                    }
                    if inspect {
                        save(&format!("attention{i}"), z, 2048)?;
                    } else if detail {
                        save("attention", z, 2048)?;
                    }
                    linear(tmp, z, mix("o_proj.weight"), 2048);
                }
                Cache::Mamba { conv, ssm } => {
                    project(z, "mixer.in_proj_z.weight", 3072, 0);
                    project(&self.dt, "mixer.in_proj_dt.weight", 24, 0);
                    if inspect {
                        save(&format!("z{i}"), z, 3072)?;
                    }
                    for (name, dest, width) in
                        [("x", x, 3072), ("b", &self.b, 128), ("c", &self.c, 128)]
                    {
                        project(dest, &format!("mixer.in_proj_{name}.weight"), width, 0);
                        if inspect {
                            save(&format!("{name}{i}"), dest, width)?;
                        }
                    }
                    let recurrent = |[gate, up, b, c, dt]: [&E::Buffer; 5],
                                     conv: &E::Buffer,
                                     ssm: &E::Buffer,
                                     rows|
                     -> Result<()> {
                        let emit = |op: Op, buffers: &[&E::Buffer]| -> Result<()> {
                            if let Some((cut, states)) = fork {
                                let (conv, ssm) = &states[i / 4];
                                let saved = if matches!(op, Op::Scan { .. }) {
                                    ssm
                                } else {
                                    conv
                                };
                                cmd.branch(op, buffers, saved, cut)
                            } else {
                                cmd.op(op, buffers);
                                Ok(())
                            }
                        };
                        for (name, dest, width, channel) in [
                            ("x", gate, 3072, 0),
                            ("b", b, 128, 3072),
                            ("c", c, 128, 3200),
                        ] {
                            emit(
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
                            )?;
                        }
                        emit(
                            Op::Scan { rows },
                            &[
                                gate,
                                ssm,
                                b,
                                c,
                                dt,
                                up,
                                mix("A_log"),
                                mix("D"),
                                mix("dt_bias"),
                            ],
                        )
                    };
                    if packed {
                        for (row, lane) in lanes.iter().enumerate() {
                            let Cache::Mamba { conv, ssm } = &lane.work.layers[i] else {
                                unreachable!()
                            };
                            let w = &lane.work;
                            for (src, dst, count) in [
                                (x, &w.gate, 3072),
                                (z, &w.up, 3072),
                                (&self.b, &w.b, 128),
                                (&self.c, &w.c, 128),
                                (&self.dt, &w.dt, 24),
                            ] {
                                cmd.op(
                                    Op::Copy {
                                        offset: row * count,
                                        count,
                                    },
                                    &[dst, src],
                                );
                            }
                            recurrent([&w.gate, &w.up, &w.b, &w.c, &w.dt], conv, ssm, 1)?;
                            cmd.op(
                                Op::CopyRange {
                                    src: 0,
                                    dst: row * 3072,
                                    count: 3072,
                                },
                                &[x, &w.gate],
                            );
                        }
                    } else {
                        recurrent([x, z, &self.b, &self.c, &self.dt], conv, ssm, rows)?;
                    }
                    cmd.op(
                        Op::Norm {
                            rows,
                            groups: 2,
                            offset: 0,
                        },
                        &[n, x, mix("norm.weight")],
                    );
                    if inspect {
                        save(&format!("scan{i}"), n, 3072)?;
                    } else if detail {
                        save("scan", n, 3072)?;
                    }
                    linear(tmp, n, mix("out_proj.weight"), 3072);
                }
            }
            if detail {
                save(&format!("mix{i}"), tmp, HIDDEN)?;
            }
            cmd.op(
                Op::Add {
                    count: rows * HIDDEN,
                },
                &[h, tmp],
            );
            if detail {
                save(&format!("residual{i}"), h, HIDDEN)?;
            }
            cmd.op(
                Op::Norm {
                    rows,
                    groups: 1,
                    offset: 0,
                },
                &[n, h, w("post_attention_layernorm.weight")],
            );
            if detail {
                save(&format!("post{i}"), n, HIDDEN)?;
            }
            let gate = w("mlp.gate_proj.weight");
            let up = w("mlp.up_proj.weight");
            #[cfg(any(test, feature = "blackbear-validation"))]
            let fused =
                from_ids && rows == 1 && !packed && !trace && cmd.try_int8_swiglu(x, n, gate, up);
            #[cfg(not(any(test, feature = "blackbear-validation")))]
            let fused = false;
            if !fused {
                cmd.op(dense(matrix_rows, HIDDEN, 5120, 0), &[x, n, gate]);
                cmd.op(dense(matrix_rows, HIDDEN, 5120, 0), &[z, n, up]);
                if inspect {
                    save(&format!("gate{i}"), x, 5120)?;
                    save(&format!("up{i}"), z, 5120)?;
                }
                cmd.op(Op::Swiglu { count: rows * 5120 }, &[x, z]);
            }
            if detail {
                save(&format!("swiglu{i}"), x, 5120)?;
            }
            linear(tmp, x, w("mlp.down_proj.weight"), 5120);
            if detail {
                save(&format!("mlp{i}"), tmp, HIDDEN)?;
            }
            cmd.op(
                Op::Add {
                    count: rows * HIDDEN,
                },
                &[h, tmp],
            );
            if trace {
                save(&format!("block{i}"), h, HIDDEN)?;
            } else if output && let Some(dest) = self.watch.get(&i) {
                cmd.op(
                    Op::Copy {
                        offset: last,
                        count: HIDDEN,
                    },
                    &[dest, h],
                );
            }
        }
        #[cfg(test)]
        cmd.layer_boundary(self.layers.len());
        if self.model.mode != Mode::CausalLm {
            cmd.op(
                Op::Norm {
                    rows,
                    groups: 1,
                    offset: 0,
                },
                &[n, h, &weights["model.norm.weight"]],
            );
            return Ok(cmd);
        }
        let heads = if packed { rows } else { 1 };
        #[cfg(all(test, target_os = "macos"))]
        let heads = if draft.is_some() { rows } else { heads };
        if output {
            cmd.op(
                Op::Norm {
                    rows: heads,
                    groups: 1,
                    offset: if heads == rows { 0 } else { last },
                },
                &[n, h, &weights["model.norm.weight"]],
            );
            cmd.op(
                dense(heads, HIDDEN, VOCAB, 0),
                &[&self.logits, n, &weights["model.embed_tokens.weight"]],
            );
        }
        Ok(cmd)
    }
}
