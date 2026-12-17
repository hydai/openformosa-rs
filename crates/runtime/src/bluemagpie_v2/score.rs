//! V2 phone embeddings, 100 Hz causal score blocks, 50 Hz folding and
//! per-unit text projection. The speaker prior is supplied by the caller.
use super::*;

pub(super) const W: usize = 768;
const TEXT: usize = 1536;
const SPEAKER: usize = 192;
const REC: usize = 17;
pub const VOICE_SIZE: usize = SPEAKER + REC * 2;

#[derive(Debug, Clone, Copy)]
pub struct Unit {
    pub phone: usize,
    pub language: usize,
    pub ticks: usize,
    pub stress: usize,
}

pub struct ScoreInput<'a> {
    pub units: &'a [Unit],
    /// One row per unit, including silent units, in the frozen Barbet space.
    pub states: &'a [f32],
    /// Speaker prior, raw recording values and their validity mask.
    pub voice: &'a [f32],
}
pub struct ScoreOutput {
    pub hard: Vec<f32>,
    pub context: Vec<f32>,
    pub global_pair: Vec<f32>,
    pub controls: Vec<f32>,
    pub score: Vec<f32>,
    pub timing: Timing,
    pub wall_ms: f64,
}

impl ScoreInput<'_> {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            (1..=MAX_FRAMES * 2).contains(&self.units.len())
                && self.states.len() == self.units.len() * TEXT
                && self.voice.len() == VOICE_SIZE
                && self.states.iter().chain(self.voice).all(|x| x.is_finite())
                && self.voice[SPEAKER + REC..]
                    .iter()
                    .all(|&v| v == 0. || v == 1.),
            "invalid score features"
        );
        let mut ticks = 0;
        for u in self.units {
            ensure!(
                u.phone < 614
                    && (1..=3).contains(&u.language)
                    && u.stress < 4
                    && (1..=MAX_FRAMES * 2).contains(&u.ticks),
                "invalid phone"
            );
            ticks += u.ticks;
        }
        ensure!(
            ticks <= MAX_FRAMES * 2 && ticks % 2 == 0,
            "expected a bounded even number of control ticks"
        );
        Ok(())
    }
}

struct Expansion {
    scalars: Vec<f32>,
    indices: Vec<usize>,
    trace: Vec<f32>,
}
fn expand(units: &[Unit], trace: bool) -> Expansion {
    let ticks: usize = units.iter().map(|u| u.ticks).sum();
    let mut scalars = Vec::with_capacity(ticks * 8);
    let mut indices = Vec::with_capacity(ticks);
    let mut rows = Vec::new();
    for (id, u) in units.iter().enumerate() {
        for j in 0..u.ticks {
            let centre = j as f64 + 0.5;
            let span = u.ticks as f64;
            let controls = [
                (centre / span) as f32,
                (centre * 0.01) as f32,
                ((span - centre) * 0.01) as f32,
                (j + 1 == u.ticks) as u8 as f32,
                0.,
                0.,
                0.,
                0.,
            ];
            indices.push(id);
            scalars.extend(controls);
            if trace {
                rows.extend([
                    u.phone as f32,
                    u.language as f32,
                    0.,
                    u.stress as f32,
                    id as f32,
                ]);
                rows.extend(controls);
            }
        }
    }
    Expansion {
        scalars,
        indices,
        trace: rows,
    }
}

fn embed(t: &Table<Vec<f32>>, units: &[Unit], x: &Expansion) -> Vec<f32> {
    let mut out = project(t, "score.scalars", &x.scalars, 8);
    let phone = &t["score.phone.weight"];
    let language = &t["score.language.weight"];
    let tone = &t["score.tone.weight"];
    let stress = &t["score.stress.weight"];
    for (row, &id) in out.as_chunks_mut::<W>().0.iter_mut().zip(&x.indices) {
        let u = units[id];
        for j in 0..W {
            row[j] += phone[u.phone * W + j]
                + language[u.language * W + j]
                + tone[j]
                + stress[u.stress * W + j];
        }
    }
    out
}

fn global(t: &Table<Vec<f32>>, voice: &[f32]) -> Vec<f32> {
    let mlp = |name: &str, x: &[f32]| {
        let mut v = project(t, &format!("{name}.0"), x, x.len());
        for y in &mut v {
            *y /= 1. + (-*y).exp();
        }
        project(t, &format!("{name}.2"), &v, D)
    };
    let mut g = mlp("spk_in", &voice[..SPEAKER]);
    g.extend_from_slice(&t["spk_null"]);
    for (x, s) in g.iter_mut().zip(t["style_null"].iter().cycle()) {
        *x += s;
    }
    let mut rec = voice[SPEAKER..].to_vec();
    if rec[REC..].contains(&1.) {
        for j in 0..REC {
            rec[j] = ((rec[j] - t["rec_mean"][j]) / t["rec_sd"][j]).clamp(-3., 3.) * rec[REC + j];
        }
        for (x, r) in g.iter_mut().zip(mlp("rec_in", &rec)) {
            *x += r;
        }
    }
    host_norm(t, "cond_norm", &mut g);
    g
}

impl<E: Engine> Network<E> {
    pub(super) fn encode_score(&self, input: &ScoreInput, trace: bool) -> Result<ScoreOutput> {
        let begin = Instant::now();
        let x = expand(input.units, trace);
        let ticks = x.indices.len();
        let frames = ticks / 2;
        let count = input.units.len();
        let tile = self.engine.prefill_tile();
        let padded = ticks.next_multiple_of(tile);
        let pair_size = frames.next_multiple_of(tile) * TEXT;
        let size = (padded * W).max(pair_size);
        let mut h = self.engine.zeros(size)?;
        h.write(&embed(&self.host, input.units, &x));
        let wide = self.engine.zeros(padded * 4 * W)?;
        let tmp = self.engine.zeros(size)?;
        let norm = self.engine.zeros(size)?;
        let mut text = self.engine.zeros(count.next_multiple_of(tile) * TEXT)?;
        text.write(input.states);
        let hard = self.engine.zeros(pair_size / 2)?;
        let global_pair = global(&self.host, input.voice);
        let cmd = self.engine.begin()?;
        let op = |op, b: &[&E::Buffer]| cmd.op(Op::Speech(op), b);
        let layer_norm = |dst: &E::Buffer, src: &E::Buffer, key: &str, rows, width| {
            op(
                SpeechOp::Norm {
                    rows,
                    width,
                    codec: false,
                },
                &[
                    dst,
                    src,
                    &self.weights[&format!("{key}.weight")],
                    &self.weights[&format!("{key}.bias")],
                ],
            );
        };
        let linear = |dst: &E::Buffer, src: &E::Buffer, key: &str, shape: [usize; 3], act| {
            self.linear(&cmd, [dst, src], key, shape);
            op(
                SpeechOp::Bias {
                    rows: shape[0],
                    width: shape[2],
                    act,
                },
                &[dst, &self.weights[&format!("{key}.bias")]],
            );
        };
        for i in 0..7 {
            let key = |suffix: &str| format!("score.blocks.{i}.{suffix}");
            layer_norm(&norm, &h, &key("norm"), ticks, W);
            op(
                SpeechOp::Conv {
                    frames: ticks,
                    width: W,
                    dilation: i % 3 + 1,
                    batch: 1,
                },
                &[
                    &tmp,
                    &norm,
                    &self.weights[&key("conv.weight")],
                    &self.weights[&key("conv.bias")],
                ],
            );
            linear(
                &wide,
                &tmp,
                &key("ff.0"),
                [ticks, W, W * 4],
                Activation::Silu,
            );
            self.linear(&cmd, [&tmp, &wide], &key("ff.2"), [ticks, W * 4, W]);
            let bias = &self.weights[&key("ff.2.bias")];
            op(
                SpeechOp::Skip {
                    rows: ticks,
                    width: W,
                    codec: false,
                },
                &[&h, &tmp, bias, bias],
            );
        }
        // Adjacent valid ticks already occupy one 1536-element row.
        linear(
            &tmp,
            &h,
            "microtiming.project.0",
            [frames, 2 * W, W],
            Activation::Silu,
        );
        linear(
            &hard,
            &tmp,
            "microtiming.project.2",
            [frames, W, W],
            Activation::Linear,
        );
        layer_norm(&wide, &text, "bridge.projection.0", count, TEXT);
        linear(
            &tmp,
            &wide,
            "bridge.projection.1",
            [count, TEXT, W],
            Activation::Silu,
        );
        linear(
            &norm,
            &tmp,
            "bridge.projection.3",
            [count, W, W],
            Activation::Linear,
        );
        let timing = cmd.finish()?;
        let hard = hard.read(0..frames * W);
        let units = norm.read(0..count * W);
        let mut context = Vec::with_capacity(frames * W);
        for &idx in x.indices.iter().step_by(2) {
            context.extend_from_slice(&units[idx * W..(idx + 1) * W]);
        }
        let score = if trace { h.read(0..ticks * W) } else { vec![] };
        ensure!(
            hard.iter()
                .chain(&context)
                .chain(&global_pair)
                .chain(&score)
                .all(|v| v.is_finite()),
            "nonfinite score output"
        );
        Ok(ScoreOutput {
            hard,
            context,
            global_pair,
            controls: x.trace,
            score,
            timing,
            wall_ms: elapsed(begin),
        })
    }
}

#[test]
fn boundaries_and_odd_phones() {
    let u = Unit {
        phone: 1,
        language: 1,
        ticks: 3,
        stress: 2,
    };
    let units = [u, Unit { ticks: 1, ..u }];
    let x = expand(&units, true);
    assert_eq!(x.indices, [0, 0, 0, 1]);
    assert_eq!(&x.scalars[16..20], &[2.5 / 3., 0.025, 0.005, 1.]);
    assert_eq!(&x.scalars[24..28], &[0.5, 0.005, 0.005, 1.]);
    let valid = ScoreInput {
        units: &units,
        states: &[0.; 2 * TEXT],
        voice: &[0.; VOICE_SIZE],
    };
    assert!(valid.validate().is_ok());
    for bad in [
        u,
        Unit {
            phone: 614,
            ticks: 2,
            ..u
        },
        Unit { ticks: 0, ..u },
        Unit {
            ticks: 2,
            stress: 4,
            ..u
        },
    ] {
        assert!(
            ScoreInput {
                units: &[bad],
                states: &[0.; TEXT],
                ..valid
            }
            .validate()
            .is_err()
        );
    }
}
