//! V2 flow and semantic decoder. The reference host supplies score features,
//! prefix, global conditioning, noise and guidance. Decoded frames are an
//! intermediate tensor. Assembly or the host must finish edits and apply AudioSeal.
use super::{
    istft,
    ops::{Activation, D, SpeechOp},
};
use crate::{
    Timing,
    ops::{
        Encoder, Engine, Op, Storage,
        cpu::{Cpu, gemm},
    },
};
use anyhow::{Context, Result, ensure};

use serde_json::Value;
use std::{
    collections::HashMap,
    path::Path,
    time::{Duration, Instant},
};

#[path = "flow.rs"]
pub mod flow;
use flow::{FlowOptions, FlowOutputTile, FlowWeights, Profile, Selection};

#[path = "acoustic_weights.rs"]
mod acoustic_weights;
use acoustic_weights::{Checked, read_weights};
pub use acoustic_weights::{DecoderMode, FileLoad, SpeechLoad};

#[path = "english.rs"]
mod english;
pub use english::English;
#[path = "g2p.rs"]
mod g2p;
#[path = "head.rs"]
mod head;
pub use head::{NumberHead, NumberReadings};
#[path = "score.rs"]
mod score;
#[path = "seal.rs"]
mod seal;
pub use seal::{AudioSeal, MAX_SEAL_SAMPLES, SealDetail, SealProfile, SealStage, SealThreads};

#[path = "timing.rs"]
mod timing;
#[path = "voice.rs"]
mod voice;
pub use score::{ScoreInput, ScoreOutput, Unit, VOICE_SIZE};
pub use timing::{TimingInput, TimingOutput};
pub use voice::{VoiceOutput, VoicePrior};

pub const MAX_FRAMES: usize = 1024;
const LATENT: usize = 32;
const DEPTH: usize = 12;
const DEC_PAD: usize = 3;
type Table<B> = HashMap<String, B>;

pub struct Conditions<'a> {
    pub hard: &'a [f32],
    pub context: &'a [f32],
    /// Normalized speaker, style and recording projections for both CFG branches.
    pub global_pair: &'a [f32],
    pub known: &'a [f32],
    pub scale: &'a [f32],
    pub noise: &'a [f32],
    pub steps: usize,
}
impl Conditions<'_> {
    fn validate(&self) -> Result<usize> {
        let n = self.scale.len();
        ensure!(
            (1..=MAX_FRAMES).contains(&n) && (1..=32).contains(&self.steps),
            "invalid frame or Euler count"
        );
        for (x, len) in [
            (self.hard, n * 768),
            (self.context, n * 768),
            (self.global_pair, 2 * D),
            (self.known, n * LATENT),
            (self.scale, n),
            (self.noise, n * LATENT),
        ] {
            ensure!(
                x.len() == len && x.iter().all(|v| v.is_finite()),
                "invalid V2 conditioning data"
            );
        }
        Ok(n)
    }
}
pub struct Output {
    pub profile: Option<flow::Trace>,
    pub values: Vec<f32>,
    pub first_velocity: Vec<f32>,
    pub timing: Timing,
    pub wall_ms: f64,
}

/// Host intervals. Only metal and decoder are subtracted from total load
/// time. The speech profile also reports the optional background work.
#[derive(Default)]
pub struct RendererLoad {
    pub metal: Duration,
    pub decoder: Duration,
    pub speech: SpeechLoad,
    pub storage: flow::FlowStorage,
}

pub struct Renderer {
    pub backend: String,
    pub load: RendererLoad,
    inner: Box<dyn Run>,
    pub(super) flow_output: FlowOutputTile,
}
trait Run {
    fn load_timing(&mut self, dir: &Path) -> Result<()>;
    fn predict(
        &self,
        input: &TimingInput,
        trace: bool,
        window: crate::ops::WindowSink<'_>,
    ) -> Result<TimingOutput>;
    fn score(&self, input: &ScoreInput, trace: bool) -> Result<ScoreOutput>;
    fn flow(&self, c: &Conditions<'_>, n: usize, output: Selection) -> Result<Output>;
    fn decode(&self, z: &[f32]) -> Result<Output>;
}
struct Network<E: Engine> {
    flow_options: FlowOptions,
    engine: E,
    host: Table<Vec<f32>>,
    weights: Table<E::Buffer>,
    bf16: Table<E::Buffer>,
}

/// The two pinned safetensors must remain immutable during construction.
impl Renderer {
    pub fn cpu(bundle: &Path, codec: &Path) -> Result<Self> {
        Self::cpu_with_decoder(bundle, codec, DecoderMode::Sequential)
    }
    pub fn cpu_with_decoder(bundle: &Path, codec: &Path, mode: DecoderMode) -> Result<Self> {
        let mut load = RendererLoad::default();
        let inner = Box::new(Network::load(Cpu, bundle, codec, mode, &mut load)?);
        Ok(Self {
            backend: "cpu".to_owned(),
            flow_output: FlowOutputTile::Inherit,
            inner,
            load,
        })
    }
    #[cfg(target_os = "macos")]
    pub fn metal(bundle: &Path, codec: &Path, tensor: bool) -> Result<Self> {
        Self::metal_with_decoder(bundle, codec, tensor, DecoderMode::Sequential)
    }
    #[cfg(target_os = "macos")]
    pub fn metal_with_decoder(
        bundle: &Path,
        codec: &Path,
        tensor: bool,
        mode: DecoderMode,
    ) -> Result<Self> {
        Self::metal_flow(
            bundle,
            codec,
            tensor,
            mode,
            FlowOptions::default(),
            flow::FlowOutputTile::Inherit,
        )
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn metal_flow(
        bundle: &Path,
        codec: &Path,
        tensor: bool,
        mode: DecoderMode,
        flow_options: FlowOptions,
        output: flow::FlowOutputTile,
    ) -> Result<Self> {
        let start = Instant::now();
        let e = crate::ops::metal::Metal::speech(tensor, flow_options, output)?;
        let mut load = RendererLoad {
            metal: start.elapsed(),
            ..Default::default()
        };
        load.storage.mode = flow_options.weights;
        let backend = format!("metal:{}", e.name());
        let mut inner = Box::new(Network::load(e, bundle, codec, mode, &mut load)?);
        inner.flow_options = flow_options;
        Ok(Self {
            backend,
            flow_output: output,
            inner,
            load,
        })
    }
    /// Encode one complete 100 Hz control sequence. Trace includes expanded
    /// control rows and the intermediate score features only on request.
    pub fn score(&self, input: &ScoreInput, trace: bool) -> Result<ScoreOutput> {
        input.validate()?;
        #[cfg(target_os = "macos")]
        return objc2::rc::autoreleasepool(|_| self.inner.score(input, trace));
        #[cfg(not(target_os = "macos"))]
        self.inner.score(input, trace)
    }
    pub fn flow(&self, c: &Conditions<'_>) -> Result<Output> {
        self.flow_for_request(c, self.default_selection())
    }
    pub(super) fn default_selection(&self) -> Selection {
        Selection {
            output: self.flow_output,
            bf16: self.load.storage.mode == FlowWeights::Bf16,
        }
    }

    pub(super) fn flow_for_request(&self, c: &Conditions<'_>, output: Selection) -> Result<Output> {
        let n = c.validate()?;
        ensure!(
            self.load.storage.mode == FlowWeights::Dual
                || output.bf16 == self.default_selection().bf16,
            "requested Flow weight format was not loaded"
        );
        #[cfg(target_os = "macos")]
        return objc2::rc::autoreleasepool(|_| self.inner.flow(c, n, output));
        #[cfg(not(target_os = "macos"))]
        self.inner.flow(c, n, output)
    }
    /// Decoder stage only. Return rows for the upstream join and watermark stages.
    pub fn decode(&self, z: &[f32]) -> Result<Output> {
        ensure!(
            z.len().is_multiple_of(LATENT)
                && (1..=MAX_FRAMES).contains(&(z.len() / LATENT))
                && z.iter().all(|v| v.is_finite()),
            "invalid V2 latent"
        );
        #[cfg(target_os = "macos")]
        return objc2::rc::autoreleasepool(|_| self.inner.decode(z));
        #[cfg(not(target_os = "macos"))]
        self.inner.decode(z)
    }
}

fn project(t: &Table<Vec<f32>>, name: &str, x: &[f32], inner: usize) -> Vec<f32> {
    let w = &t[&format!("{name}.weight")];
    let n = x.len() / inner;
    let d = w.len() / inner;
    let mut y = vec![0.; n * d];
    gemm(&mut y, x, w, [n, d, inner], [inner, inner, d], true, 1.);
    if let Some(b) = t.get(&format!("{name}.bias")) {
        for row in y.chunks_exact_mut(d) {
            for (v, t) in row.iter_mut().zip(b) {
                *v += t;
            }
        }
    }
    y
}

fn host_norm(t: &Table<Vec<f32>>, name: &str, values: &mut [f32]) {
    let weight = &t[&format!("{name}.weight")];
    let bias = &t[&format!("{name}.bias")];
    let d = weight.len();
    for row in values.chunks_exact_mut(d) {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
        let var = row
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / d as f64;
        let scale = ((var as f32) + 1e-5).sqrt().recip();
        for (j, x) in row.iter_mut().enumerate() {
            *x = (*x - mean as f32) * scale * weight[j] + bias[j];
        }
    }
}

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
fn add(t: &mut Timing, a: Timing) {
    t.encode_ms += a.encode_ms;
    t.wait_ms += a.wait_ms;
    t.gpu_ms += a.gpu_ms;
    t.tensor_dispatches += a.tensor_dispatches;
    t.flow_small_dispatches += a.flow_small_dispatches;
    t.flow_fused_dispatches += a.flow_fused_dispatches;
    t.flow_output_dispatches += a.flow_output_dispatches;
    for (dst, n) in t
        .flow_bf16_dispatches
        .iter_mut()
        .zip(a.flow_bf16_dispatches)
    {
        *dst += n;
    }
}

// Checked::open has verified the entire immutable renderer. Restrict
// packing to the exact 3 x 12 x 2 matrix names, never shape alone.
fn flow_matrix(key: &str) -> bool {
    let mut parts = key.split('.');
    matches!(parts.next(), Some("fine" | "coarse" | "refine"))
        && parts.next().is_some_and(|s| {
            s.parse::<usize>()
                .is_ok_and(|i| i < DEPTH && i.to_string() == s)
        })
        && parts.next() == Some("ff")
        && matches!(parts.next(), Some("0" | "2"))
        && parts.next() == Some("weight")
        && parts.next().is_none()
}

struct Scratch<B> {
    hidden: B,
    paired: B,
    tmp: B,
    norm: B,
    wide: B,
    up: B,
}
impl<E: Engine> Network<E> {
    fn load(
        engine: E,
        bundle: &Path,
        codec: &Path,
        mode: DecoderMode,
        load: &mut RendererLoad,
    ) -> Result<Self> {
        let mut host = Table::new();
        let mut weights = Table::new();
        let mut bf16 = Table::new();
        let storage = &mut load.storage;
        let pin: Value =
            serde_json::from_str(include_str!("../../../../references/bluemagpie-v2.json"))?;
        let export: Value = serde_json::from_str(include_str!(
            "../../../../references/bluemagpie-v2-decoder.json"
        ))?;
        ensure!(
            pin["revision"] == export["revision"]
                && export["source"] == pin["files"]["codec32_semantic_vae.pt"]["sha256"],
            "incompatible V2 export"
        );
        let mut mask = vec![0.; score::W];
        let mut insert =
            |key: &str, mut v: Vec<f32>, stats: &mut FileLoad, renderer: bool| -> Result<()> {
                // Every tick is valid. Fold the last two mask columns into
                // the bias so both GPU GEMMs have a tile-aligned inner width.
                if key == "microtiming.project.0.weight" {
                    let start = Instant::now();
                    for (cell, row) in mask.iter_mut().zip(v.as_chunks::<1538>().0) {
                        *cell += row[1536] + row[1537];
                    }
                    v = v
                        .as_chunks::<1538>()
                        .0
                        .iter()
                        .flat_map(|row| row[..1536].iter().copied())
                        .collect();
                    stats.reorder_ns += start.elapsed().as_nanos();
                } else if key == "microtiming.project.0.bias" {
                    let start = Instant::now();
                    for (cell, b) in mask.iter_mut().zip(v) {
                        *cell += b;
                    }
                    stats.reorder_ns += start.elapsed().as_nanos();
                    return Ok(());
                }
                let prefix = key.split('.').next().unwrap();
                if key.starts_with("score.blocks.")
                    || matches!(
                        prefix,
                        "bridge"
                            | "microtiming"
                            | "fine"
                            | "coarse"
                            | "refine"
                            | "down"
                            | "up"
                            | "output"
                            | "blocks50"
                            | "blocks100"
                            | "norm"
                            | "upsample"
                    )
                {
                    if key.ends_with(".conv.weight") || key.ends_with(".dw.weight") {
                        let start = Instant::now();
                        let width = if prefix == "score" { score::W } else { D };
                        let taps = v.len() / width;
                        v = (0..v.len())
                            .map(|i| v[(i % width) * taps + i / width])
                            .collect();
                        stats.reorder_ns += start.elapsed().as_nanos();
                        stats.transposes += 1;
                    }
                    let start = Instant::now();
                    let projection = renderer && flow_matrix(key);
                    if projection && storage.mode != FlowWeights::Fp32 {
                        let packed = engine.upload_flow_bf16(&v)?;
                        storage.pack_ns += start.elapsed().as_nanos();
                        storage.bf16_bytes += packed.metal_bytes();
                        storage.bf16_count += 1;
                        ensure!(
                            bf16.insert(key.to_owned(), packed).is_none(),
                            "duplicate packed matrix"
                        );
                    }
                    if !projection || storage.mode != FlowWeights::Bf16 {
                        let copy = Instant::now();
                        let buffer = engine.upload(v)?;
                        if projection {
                            storage.fp32_upload_ns += copy.elapsed().as_nanos();
                            storage.fp32_count += 1;
                            storage.fp32_bytes += buffer.metal_bytes();
                        }
                        weights.insert(key.to_owned(), buffer);
                    }
                    stats.upload_ns += start.elapsed().as_nanos();
                    stats.uploads += 1;
                } else if matches!(
                    prefix,
                    "score"
                        | "spk_in"
                        | "spk_null"
                        | "style_null"
                        | "rec_mean"
                        | "rec_sd"
                        | "rec_in"
                        | "cond_norm"
                        | "cond_blocks"
                        | "hard"
                        | "context"
                        | "known"
                        | "input"
                        | "time"
                        | "stem"
                        | "latent_mean"
                        | "latent_std"
                        | "head"
                ) {
                    host.insert(key.to_string(), v);
                }
                Ok(())
            };
        let name = "renderer.safetensors";
        let (decoder, decode_start) = load.speech.prepare(
            mode,
            || {
                Checked::open(bundle, name, &pin["files"][name])?.visit(|k, v, stats| {
                    insert(
                        k.strip_prefix("flow.").unwrap_or(k),
                        v,
                        stats,
                        k.starts_with("flow."),
                    )
                })
            },
            || Checked::open(codec, "decoder.safetensors", &export["decoder"]),
        )?;
        load.speech.decoder = decoder.visit(|k, v, stats| {
            let key = k.replacen("up.", "upsample.", 1);
            insert(&key, v, stats, false)
        })?;
        ensure!(
            storage.fp32_count == usize::from(storage.mode != FlowWeights::Bf16) * 6 * DEPTH
                && storage.bf16_count == usize::from(storage.mode != FlowWeights::Fp32) * 6 * DEPTH,
            "unexpected Flow matrix set"
        );
        load.decoder = decode_start.elapsed();
        let start = Instant::now();
        weights.insert("microtiming.project.0.bias".into(), engine.upload(mask)?);
        load.speech.mask_ns = start.elapsed().as_nanos();
        Ok(Self {
            flow_options: FlowOptions::default(),
            bf16,
            engine,
            host,
            weights,
        })
    }
    fn scratch(&self, rows: usize) -> Result<Scratch<E::Buffer>> {
        let size = rows.next_multiple_of(self.engine.prefill_tile()) * D;
        let z = |k| self.engine.zeros(k);
        Ok(Scratch {
            hidden: z(size)?,
            paired: z(size)?,
            tmp: z(size)?,
            norm: z(size)?,
            wide: z(size * 4)?,
            up: z(size * 2)?,
        })
    }
    fn linear(
        &self,
        cmd: &E::Commands<'_>,
        buffers: [&E::Buffer; 2],
        key: &str,
        shape: [usize; 3],
    ) {
        let [rows, inner, cols] = shape;
        let rows = rows.next_multiple_of(self.engine.prefill_tile());
        cmd.op(
            Op::Linear {
                rows,
                inner,
                cols,
                offset: 0,
            },
            &[
                buffers[0],
                buffers[1],
                &self.weights[&format!("{key}.weight")],
            ],
        );
    }
    fn norm(
        &self,
        cmd: &E::Commands<'_>,
        dst: &E::Buffer,
        src: &E::Buffer,
        key: &str,
        rows: usize,
        codec: bool,
    ) {
        cmd.op(
            Op::Speech(SpeechOp::Norm {
                rows,
                codec,
                width: D,
            }),
            &[
                dst,
                src,
                &self.weights[&format!("{key}.weight")],
                &self.weights[&format!("{key}.bias")],
            ],
        );
    }

    // Branches remain contiguous. Only independent matrix products see
    // padded rows, never the normalization, causal convolution or CFG.
    fn blocks(
        &self,
        cmd: &E::Commands<'_>,
        s: &Scratch<E::Buffer>,
        group: &str,
        n: usize,
        inject: Option<(&E::Buffer, usize)>,
        output: Selection,
    ) {
        let codec = inject.is_none();
        let count = match group {
            "blocks50" => 4,
            _ => DEPTH,
        };
        let rows = if codec { n } else { 2 * n };
        let h = if group == "coarse" {
            &s.paired
        } else {
            &s.hidden
        };
        let (ff1, ff2, width, act) = if codec {
            ("pw1", "pw2", 3 * D, Activation::Gelu)
        } else {
            ("ff.0", "ff.2", 4 * D, Activation::Silu)
        };
        let small = self.flow_options.small(codec, rows);
        let project = |buffers: [&E::Buffer; 2], key: &str, inner: usize, cols: usize| {
            let weights = if !codec && output.bf16 {
                &self.bf16
            } else {
                &self.weights
            };
            let op = if small || output.output.extend_output(codec, rows, inner) {
                Op::Speech(SpeechOp::FlowGemm { rows, inner, cols })
            } else {
                Op::Linear {
                    rows: rows.next_multiple_of(self.engine.prefill_tile()),
                    inner,
                    cols,
                    offset: 0,
                }
            };
            cmd.op(
                op,
                &[buffers[0], buffers[1], &weights[&format!("{key}.weight")]],
            );
        };
        for i in 0..count {
            let p = format!("{group}.{i}");
            let key = |k: &str| format!("{p}.{k}");
            let w = |k: &str| &self.weights[&key(k)];
            if let Some((g, offset)) = inject {
                cmd.op(
                    Op::Speech(SpeechOp::Inject {
                        frames: n,
                        layer: offset + i,
                    }),
                    &[h, g],
                );
                self.norm(cmd, &s.norm, h, &key("norm"), rows, false);
                cmd.op(
                    Op::Speech(SpeechOp::Conv {
                        frames: n,
                        dilation: i % 3 + 1,
                        width: D,
                        batch: 2,
                    }),
                    &[&s.tmp, &s.norm, w("conv.weight"), w("conv.bias")],
                );
            } else {
                cmd.op(
                    Op::Speech(SpeechOp::Conv {
                        frames: n,
                        dilation: 0,
                        width: D,
                        batch: 1,
                    }),
                    &[&s.norm, h, w("dw.weight"), w("dw.bias")],
                );
                self.norm(cmd, &s.tmp, &s.norm, &key("norm"), rows, true);
            }
            let bias = w(&format!("{ff1}.bias"));
            if small && self.flow_options.fuse_silu {
                // Only the next row-wise projection reads the padded rows.
                cmd.op(
                    Op::Speech(SpeechOp::FlowSilu {
                        rows: rows.next_multiple_of(16),
                    }),
                    &[&s.wide, &s.tmp, w(&format!("{ff1}.weight")), bias],
                );
            } else {
                project([&s.wide, &s.tmp], &key(ff1), D, width);
                cmd.op(
                    Op::Speech(SpeechOp::Bias { rows, width, act }),
                    &[&s.wide, bias],
                );
            }
            project([&s.tmp, &s.wide], &key(ff2), width, D);
            let bias = w(&format!("{ff2}.bias"));
            cmd.op(
                Op::Speech(SpeechOp::Skip {
                    rows,
                    codec,
                    width: D,
                }),
                &[h, &s.tmp, bias, if codec { w("gamma") } else { bias }],
            );
        }
    }

    fn velocity(
        &self,
        s: &mut Scratch<E::Buffer>,
        n: usize,
        g: &E::Buffer,
        output: Selection,
    ) -> Result<crate::ops::CommandProfile> {
        let cmd = if self.flow_options.profile == Profile::Stages {
            self.engine.begin_sampled()?
        } else {
            self.engine.begin()?
        };
        self.blocks(&cmd, s, "fine", n, Some((g, 0)), output);
        let pairs = n.div_ceil(2);
        cmd.op(Op::Speech(SpeechOp::Pack(n)), &[&s.up, &s.hidden]);
        self.linear(&cmd, [&s.paired, &s.up], "down", [2 * pairs, 2 * D, D]);
        cmd.op(
            Op::Speech(SpeechOp::Bias {
                rows: 2 * pairs,
                width: D,
                act: Activation::Linear,
            }),
            &[&s.paired, &self.weights["down.bias"]],
        );
        self.blocks(&cmd, s, "coarse", pairs, Some((g, DEPTH)), output);
        self.linear(&cmd, [&s.up, &s.paired], "up", [2 * pairs, D, D * 2]);
        cmd.op(
            Op::Speech(SpeechOp::Merge(n)),
            &[&s.hidden, &s.up, &self.weights["up.bias"]],
        );
        self.blocks(&cmd, s, "refine", n, Some((g, 2 * DEPTH)), output);
        self.norm(&cmd, &s.norm, &s.hidden, "output.0", n * 2, false);
        self.linear(&cmd, [&s.tmp, &s.norm], "output.1", [n * 2, D, LATENT]);
        cmd.op(
            Op::Speech(SpeechOp::Bias {
                rows: (n * 2).next_multiple_of(self.engine.prefill_tile()),
                width: LATENT,
                act: Activation::Linear,
            }),
            &[&s.tmp, &self.weights["output.1.bias"]],
        );
        if self.flow_options.profile == Profile::Off {
            Ok(crate::ops::CommandProfile {
                command: cmd.finish()?,
                ..Default::default()
            })
        } else {
            cmd.finish_measured()
        }
    }
}

impl<E: Engine> Run for Network<E> {
    fn load_timing(&mut self, dir: &Path) -> Result<()> {
        self.load_timing_weights(dir)
    }
    fn predict(
        &self,
        input: &TimingInput,
        trace: bool,
        window: crate::ops::WindowSink<'_>,
    ) -> Result<TimingOutput> {
        self.predict_timing(input, trace, window)
    }
    fn score(&self, input: &ScoreInput, trace: bool) -> Result<ScoreOutput> {
        self.encode_score(input, trace)
    }
    fn flow(&self, c: &Conditions<'_>, n: usize, output: Selection) -> Result<Output> {
        let begin = Instant::now();
        let t = &self.host;
        let mut base = project(t, "hard", c.hard, 768);
        let context = project(t, "context", c.context, 768);
        let known = project(t, "known", c.known, LATENT);
        let bias = &t["hard.bias"];
        for i in 0..n * D {
            base[i] += context[i];
            base[i] += known[i];
            base.push(bias[i % D] + known[i]);
        }
        let mut inject = Vec::with_capacity(36 * 2 * D);
        for i in 0..36 {
            inject.extend(project(t, &format!("cond_blocks.{i}"), c.global_pair, D));
        }
        let inject = self.engine.upload(inject)?;
        let mut s = self.scratch(n * 2)?;
        let mut z = c.noise.to_vec();
        let mut timing = Timing::default();
        let mut first_velocity = vec![];
        let mut x = vec![0.; n * 2 * D];
        let mut profile = (self.flow_options.profile != Profile::Off).then(|| flow::Trace {
            frames: n,
            setup_ms: elapsed(begin),
            steps: Vec::with_capacity(c.steps),
        });
        for k in 0..c.steps {
            let start = Instant::now();
            let time = k as f32 / c.steps as f32;
            let mut phase = [0.; 32];
            for i in 0..16 {
                let angle = time * (i as f32 * (-10000f32.ln() / 15.)).exp() * 1000.;
                (phase[i], phase[i + 16]) = angle.sin_cos();
            }
            let mut emb = project(t, "time.0", &phase, 32);
            for v in &mut emb {
                *v /= 1. + (-*v).exp();
            }
            let emb = project(t, "time.2", &emb, D);
            let input = project(t, "input", &z, LATENT);
            for (i, ((o, b), v)) in x
                .iter_mut()
                .zip(&base)
                .zip(input.iter().cycle())
                .enumerate()
            {
                *o = *v + *b + emb[i % D];
            }
            s.hidden.write(&x);
            let input_ms = elapsed(start);
            let batch = self.velocity(&mut s, n, &inject, output)?;
            add(&mut timing, batch.command);
            let read = Instant::now();
            let y = s.tmp.read(0..n * 2 * LATENT);
            let update = Instant::now();
            let (positive, negative) = y.split_at(n * LATENT);
            for i in 0..z.len() {
                let v = negative[i] + c.scale[i / LATENT] * (positive[i] - negative[i]);
                z[i] += v / c.steps as f32;
            }
            ensure!(z.iter().all(|v| v.is_finite()), "nonfinite V2 Euler step");
            if k == 0 {
                first_velocity = y;
            }
            if let Some(trace) = &mut profile {
                trace.steps.push(flow::Step {
                    input_ms,
                    fused_dispatches: batch.command.flow_fused_dispatches,
                    output_dispatches: batch.command.flow_output_dispatches,
                    batch,
                    read_ms: update.duration_since(read).as_secs_f64() * 1000.,
                    update_ms: elapsed(update),
                    wall_ms: elapsed(start),
                });
            }
        }
        Ok(Output {
            profile,
            values: z,
            first_velocity,
            timing,
            wall_ms: elapsed(begin),
        })
    }

    fn decode(&self, z: &[f32]) -> Result<Output> {
        let begin = Instant::now();
        let t = &self.host;
        let frames = z.len() / LATENT;
        let n = frames + DEC_PAD;
        let mut input = vec![0.; n * 7 * LATENT];
        for row in 0..n {
            for tap in 0..7 {
                let Some(pos) = (row + tap).checked_sub(6) else {
                    continue;
                };
                let src = &z[pos.min(frames - 1) * LATENT..];
                for j in 0..LATENT {
                    input[(row * 7 + tap) * LATENT + j] =
                        (src[j] - t["latent_mean"][j]) / t["latent_std"][j];
                }
            }
        }
        let mut s = self.scratch(2 * n.next_multiple_of(self.engine.prefill_tile()))?;
        s.hidden.write(&project(t, "stem", &input, 7 * LATENT));
        let cmd = self.engine.begin()?;
        self.blocks(&cmd, &s, "blocks50", n, None, Selection::default());
        self.linear(&cmd, [&s.tmp, &s.hidden], "upsample", [n, D, 2 * D]);
        std::mem::swap(&mut s.tmp, &mut s.hidden);
        cmd.op(
            Op::Speech(SpeechOp::Bias {
                rows: 2 * n,
                width: D,
                act: Activation::Linear,
            }),
            &[&s.hidden, &self.weights["upsample.bias"]],
        );
        self.blocks(&cmd, &s, "blocks100", n * 2, None, Selection::default());
        self.norm(&cmd, &s.norm, &s.hidden, "norm", 2 * n, true);
        let timing = cmd.finish()?;
        let head = project(t, "head", &s.norm.read(0..2 * n * D), D);
        ensure!(head.iter().all(|v| v.is_finite()), "nonfinite decoder head");
        let values = istft::decode(&head, frames * 320)?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite decoder waveform"
        );
        Ok(Output {
            profile: None,
            values,
            first_velocity: vec![],
            timing,
            wall_ms: elapsed(begin),
        })
    }
}

#[test]
fn rejects_incomplete_conditions() {
    let mut example = Conditions {
        hard: &[0.; 768],
        context: &[0.; 768],
        global_pair: &[0.; 2 * D],
        known: &[0.; 32],
        scale: &[1.],
        noise: &[0.; 32],
        steps: 8,
    };
    assert_eq!(example.validate().unwrap(), 1);
    example.steps = 0;
    assert!(example.validate().is_err());
    example.steps = 8;
    example.scale = &[f32::NAN];
    assert!(example.validate().is_err());
    example.scale = &[1.; 2];
    assert!(example.validate().is_err());
}

#[test]
#[ignore = "requires the pinned V2 renderer, exported decoder and local devices"]
fn decoder_weights() -> Result<()> {
    // Compare the final parameter tables, including transposed convolution
    // filters and the bias with mask columns folded in. Read after loading,
    // without any pending inference or relying on a specific input sentence.
    fn same(key: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "{key}");
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{key}"
        );
    }
    fn compare<E: Engine>(
        reference: &Network<Cpu>,
        engine: E,
        bundle: &Path,
        codec: &Path,
        mode: DecoderMode,
    ) -> Result<()> {
        let mut load = RendererLoad::default();
        let other = Network::load(engine, bundle, codec, mode, &mut load)?;
        let trace = load.speech;
        assert_eq!(trace.preload_ns.is_some(), mode == DecoderMode::Preload);
        assert_eq!(
            (trace.renderer.transposes, trace.decoder.transposes),
            (43, 16)
        );
        assert_eq!((trace.renderer.uploads, trace.decoder.uploads), (361, 148));
        assert_eq!(reference.host.len(), other.host.len());
        assert_eq!(reference.weights.len(), other.weights.len());
        let mut values = 0;
        for (key, data) in &reference.host {
            same(key, data, &other.host[key]);
            values += data.len();
        }
        for (key, data) in &reference.weights {
            let expected = data.borrow();
            same(key, &expected, &other.weights[key].read(0..expected.len()));
            values += expected.len();
        }
        assert_eq!(values, 490_499_076);
        eprintln!(
            "decoder weights {mode:?}, {} host, {} backend, {values} FP32 values match",
            other.host.len(),
            other.weights.len()
        );
        Ok(())
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local");
    let bundle = root.join("magpie-v2-7b54570");
    let codec = root.join("magpie-v2-decoder");
    let cpu = Network::load(
        Cpu,
        &bundle,
        &codec,
        DecoderMode::Sequential,
        &mut RendererLoad::default(),
    )?;
    assert_eq!((cpu.host.len(), cpu.weights.len()), (108, 510));
    assert!(cpu.weights.contains_key("microtiming.project.0.bias"));
    compare(&cpu, Cpu, &bundle, &codec, DecoderMode::Preload)?;
    #[cfg(target_os = "macos")]
    for tensor in [false, true] {
        for mode in [DecoderMode::Sequential, DecoderMode::Preload] {
            eprintln!("decoder weights tensor_ops={tensor}");
            compare(
                &cpu,
                crate::ops::metal::Metal::speech(
                    tensor,
                    FlowOptions::default(),
                    flow::FlowOutputTile::Inherit,
                )?,
                &bundle,
                &codec,
                mode,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn v2_flow_matrix_names_are_exact() {
    for group in ["fine", "coarse", "refine"] {
        for layer in 0..12 {
            for p in [0, 2] {
                assert!(flow_matrix(&format!("{group}.{layer}.ff.{p}.weight")));
            }
        }
    }
    for k in [
        "fine.12.ff.0.weight",
        "coarse.01.ff.2.weight",
        "fine.0.ff.0.weight.x",
        "refine.0.ff.2.bias",
        "fine.0.ff.1.weight",
        "score.blocks.0.ff.2.weight",
        "blocks100.0.ff.2.weight",
        "blocks50.1.pw1.weight",
        "output.1.weight",
    ] {
        assert!(!flow_matrix(k), "{k}");
    }
}
