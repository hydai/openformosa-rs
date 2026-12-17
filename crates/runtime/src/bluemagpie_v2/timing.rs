//! Prior-only TimingModel7. The leading BOS participates in attention and can
//! carry a leading pause. The first spoken duration starts at position one.
use super::*;

const WIDTH: usize = 384;
const BOS: u32 = 316;
const LAYERS: usize = 6;

pub struct TimingInput<'a> {
    pub ids: &'a [u32],
    pub ends: &'a [u32],
    pub states: &'a [f32],
    pub speaker: &'a [f32],
}

impl TimingInput<'_> {
    fn validate(&self) -> Result<()> {
        let n = self.ids.len();
        ensure!(
            (2..=MAX_FRAMES).contains(&n)
                && self.ids[0] == BOS
                && self.ids[1..].iter().all(|&v| v < BOS),
            "invalid timing phones"
        );
        ensure!(
            self.ends.len() == n
                && self.ends[0] == 1
                && self.ends[n - 1] == 1
                && self.ends.iter().all(|&v| v <= 1),
            "invalid timing boundaries"
        );
        ensure!(
            self.states.len() == n * 1536
                && self.speaker.len() == 192
                && self
                    .states
                    .iter()
                    .chain(self.speaker)
                    .all(|v| v.is_finite()),
            "invalid timing states or speaker"
        );
        Ok(())
    }
}

pub struct TimingOutput {
    pub logits: Vec<f32>,
    /// Embedding and six block outputs, empty outside trace mode.
    pub hidden: Vec<f32>,
    pub raw_duration: Vec<u32>,
    pub duration: Vec<u32>,
    /// Global rate is one, so pauses are unchanged by tempo calibration.
    pub pause: Vec<u32>,
    pub timing: Timing,
    pub wall_ms: f64,
}

impl Renderer {
    /// The optional pinned timing export must stay immutable during loading.
    pub fn load_timing(&mut self, dir: &Path) -> Result<()> {
        self.inner.load_timing(dir)
    }
    /// Predict prior-only ticks at global rate one. Local tempo overrides are
    /// applied later by the integer timeline planner.
    pub fn predict(&self, input: &TimingInput, trace: bool) -> Result<TimingOutput> {
        self.predict_with_window(input, trace, None)
    }

    pub(crate) fn predict_with_window(
        &self,
        input: &TimingInput,
        trace: bool,
        window: crate::ops::WindowSink<'_>,
    ) -> Result<TimingOutput> {
        ensure!(
            !trace || window.is_none(),
            "per-layer timing has no single command window"
        );
        input.validate()?;
        #[cfg(target_os = "macos")]
        return objc2::rc::autoreleasepool(|_| self.inner.predict(input, trace, window));
        #[cfg(not(target_os = "macos"))]
        self.inner.predict(input, trace, window)
    }
}

fn ticks(logits: &[f32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let rows = logits.as_chunks::<3>().0;
    let mut raw = Vec::with_capacity(rows.len());
    let mut duration = Vec::with_capacity(rows.len());
    let mut pause = Vec::with_capacity(rows.len());
    for (i, &[length, gate, gap]) in rows.iter().enumerate() {
        let d = if i == 0 {
            0
        } else {
            length.exp().round_ties_even().clamp(2., 80.) as u32
        };
        raw.push(d);
        duration.push(if i == 0 {
            0
        } else {
            (f64::from(d) * 0.075_f64.exp())
                .round_ties_even()
                .clamp(2., 80.) as u32
        });
        let p = if (1. + (-gate).exp()).recip() > 0.5 {
            gap.exp().round_ties_even().clamp(3., 150.) as u32
        } else {
            0
        };
        pause.push(if i == 0 || i + 1 == rows.len() {
            p.clamp(5, 30)
        } else {
            p
        });
    }
    (raw, duration, pause)
}

fn embedding(t: &Table<Vec<f32>>, input: &TimingInput) -> Vec<f32> {
    let mut spk = project(t, "timing.spk_in.0", input.speaker, 192);
    for v in &mut spk {
        *v /= 1. + (-*v).exp();
    }
    let mut g = project(t, "timing.spk_in.2", &spk, WIDTH);
    for (i, x) in g.iter_mut().enumerate() {
        *x += t["timing.style_null"][i];
        *x += t["timing.tempo_null"][i];
    }
    host_norm(t, "timing.cond_norm", &mut g);
    let mut states = input.states.to_vec();
    host_norm(t, "timing.state.0", &mut states);
    let mut x = project(t, "timing.state.1", &states, 1536);
    x[..WIDTH].fill(0.);
    let freq: [f32; WIDTH / 2] =
        std::array::from_fn(|j| ((2 * j) as f32 * (-10000_f64.ln() / WIDTH as f64) as f32).exp());
    for (i, row) in x.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let phone = &t["timing.phone.weight"][input.ids[i] as usize * WIDTH..];
        let end = &t["timing.final.weight"][input.ends[i] as usize * WIDTH..];
        for (j, f) in freq.iter().enumerate() {
            let (sin, cos) = (i as f32 * f).sin_cos();
            for (k, pos) in [(j, sin), (j + WIDTH / 2, cos)] {
                row[k] = phone[k] + end[k] + row[k] + pos + g[k];
            }
        }
    }
    x
}

impl<E: Engine> Network<E> {
    pub(super) fn load_timing_weights(&mut self, dir: &Path) -> Result<()> {
        let pin: Value =
            serde_json::from_str(include_str!("../../../../references/bluemagpie-v2.json"))?;
        let export: Value = serde_json::from_str(include_str!(
            "../../../../references/bluemagpie-v2-timing.json"
        ))?;
        ensure!(
            pin["revision"] == export["revision"]
                && export["source"] == pin["files"]["timing_speech.pt"]["sha256"],
            "incompatible timing export"
        );
        let mut host = Table::new();
        let mut weights = Table::new();
        read_weights(dir, "timing.safetensors", &export["timing"], |key, v| {
            let name = format!("timing.{key}");
            if key.starts_with("encoder.layers.") {
                weights.insert(name, self.engine.upload(v)?);
            } else {
                host.insert(name, v);
            }
            Ok(())
        })?;
        self.host.extend(host);
        self.weights.extend(weights);
        Ok(())
    }

    pub(super) fn predict_timing(
        &self,
        input: &TimingInput,
        trace: bool,
        window: crate::ops::WindowSink<'_>,
    ) -> Result<TimingOutput> {
        ensure!(
            self.host.contains_key("timing.phone.weight"),
            "timing weights missing"
        );
        let start = Instant::now();
        let rows = input.ids.len();
        let x = embedding(&self.host, input);
        let size = rows.next_multiple_of(self.engine.prefill_tile()) * WIDTH;
        let mut h = self.engine.zeros(size)?;
        h.write(&x);
        let mut hidden = if trace { x } else { Vec::new() };
        let norm = self.engine.zeros(size)?;
        let tmp = self.engine.zeros(size)?;
        let wide = self.engine.zeros(4 * size)?;
        let mut timing = Timing::default();
        // Trace synchronizes per layer. Normal inference submits all six together.
        let mut cmd = self.engine.begin()?;
        for i in 0..LAYERS {
            let key = |s: &str| format!("timing.encoder.layers.{i}.{s}");
            let weight = |s: &str| &self.weights[&key(s)];
            for attention in [true, false] {
                let (ln, up, down, width, act) = if attention {
                    (
                        "norm1",
                        "self_attn.in_proj",
                        "self_attn.out_proj",
                        3 * WIDTH,
                        Activation::Linear,
                    )
                } else {
                    ("norm2", "linear1", "linear2", 4 * WIDTH, Activation::Gelu)
                };
                cmd.op(
                    Op::Speech(SpeechOp::Norm {
                        rows,
                        width: WIDTH,
                        codec: false,
                    }),
                    &[
                        &norm,
                        &h,
                        weight(&format!("{ln}.weight")),
                        weight(&format!("{ln}.bias")),
                    ],
                );
                self.linear(&cmd, [&wide, &norm], &key(up), [rows, WIDTH, width]);
                cmd.op(
                    Op::Speech(SpeechOp::Bias { rows, width, act }),
                    &[&wide, weight(&format!("{up}.bias"))],
                );
                let (src, inner) = if attention {
                    cmd.op(Op::Speech(SpeechOp::TimingAttention(rows)), &[&norm, &wide]);
                    (&norm, WIDTH)
                } else {
                    (&wide, width)
                };
                self.linear(&cmd, [&tmp, src], &key(down), [rows, inner, WIDTH]);
                let bias = weight(&format!("{down}.bias"));
                cmd.op(
                    Op::Speech(SpeechOp::Skip {
                        rows,
                        width: WIDTH,
                        codec: false,
                    }),
                    &[&h, &tmp, bias, bias],
                );
            }
            if trace && i + 1 < LAYERS {
                add(&mut timing, cmd.finish()?);
                hidden.extend(h.read(0..rows * WIDTH));
                cmd = self.engine.begin()?;
            }
        }
        add(&mut timing, cmd.finish_with_window(window)?);
        let mut y = h.read(0..rows * WIDTH);
        if trace {
            hidden.extend_from_slice(&y);
        }
        host_norm(&self.host, "timing.out.0", &mut y);
        let logits = project(&self.host, "timing.out.1", &y, WIDTH);
        ensure!(
            logits.iter().chain(&hidden).all(|x| x.is_finite()),
            "nonfinite timing prediction"
        );
        let (raw_duration, duration, pause) = ticks(&logits);
        Ok(TimingOutput {
            logits,
            hidden,
            raw_duration,
            duration,
            pause,
            timing,
            wall_ms: elapsed(start),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prior_timing_limits_and_calibration() {
        let (d, cal, p) = ticks(&[1., -1., 2., 10f32.ln(), 0., 2., -50., 1., 10., 20., 1., 5.]);
        assert_eq!(d, [0, 10, 2, 80]);
        assert_eq!(cal, [0, 11, 2, 80]);
        assert_eq!(p, [5, 0, 150, 30]);
    }
    #[test]
    fn requires_one_bos_and_complete_inputs() {
        let mut b = TimingInput {
            ids: &[316, 0],
            ends: &[1, 1],
            states: &[0.; 3072],
            speaker: &[0.; 192],
        };
        b.validate().unwrap();
        for ids in [&[316, 316][..], &[0, 1], &[316], &[]] {
            b.ids = ids;
            assert!(b.validate().is_err());
        }
        b.ids = &[316, 315];
        b.ends = &[1, 0];
        assert!(b.validate().is_err());
        b.ends = &[1, 1];
        b.speaker = &[f32::NAN; 192];
        assert!(b.validate().is_err());
    }
}
