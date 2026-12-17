//! Offline V2 prior synthesis. Keep decoded samples inside the renderer until
//! the complete timeline has gone through AudioSeal exactly once.
mod sampling;
pub use sampling::{Sampled, Sampling, SamplingTrace};

use super::{
    acoustic::{
        AudioSeal, Conditions, MAX_FRAMES, MAX_SEAL_SAMPLES, Renderer, SealProfile, SealThreads,
        flow::Selection,
    },
    layout,
    plan::{self, Plan, Request},
};
use crate::Timing;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{f64::consts::PI, time::Instant};

const RATE: usize = 16_000;
const TICK: usize = RATE / 100;
const HOP: usize = TICK * 2;
const WIDTH: usize = 32;
const PREFIX: usize = 150;
const CONTEXT: usize = 80;

fn samples(seconds: f64) -> Result<usize> {
    ensure!(
        (0.0..=MAX_SEAL_SAMPLES as f64 / RATE as f64).contains(&seconds),
        "invalid V2 cue or duration"
    );
    Ok((seconds * RATE as f64).round_ties_even() as usize)
}

pub(super) fn digest(x: &[f32]) -> String {
    crate::sha256(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
}

#[cfg_attr(test, derive(serde::Deserialize))]
#[derive(Debug, Serialize, Clone, Copy)]
struct Span {
    ticks: usize,
    end: usize,
    tail: Option<usize>,
    total: Option<usize>,
    explicit: bool,
}

impl Span {
    fn from_plan(req: &Request, result: &Plan) -> Self {
        let odd = result.ticks % 2;
        Self {
            ticks: result.ticks + odd,
            end: result.p[result.d.len()] + odd,
            tail: req.tail,
            total: req.total,
            explicit: req.pauses.iter().any(|&(i, _)| i == result.d.len()),
        }
    }

    fn fade(&self) -> usize {
        if self.tail.is_none() || self.total.is_some() || self.explicit {
            return 0;
        }
        // Leave 200 ms after the last phone, fade over at most 100 ms.
        self.end.saturating_sub(20).min(10) * TICK
    }
}

fn edit(decoded: &[f32], context: usize, want: usize, fade: usize) -> Result<Vec<f32>> {
    ensure!(decoded.iter().all(|x| x.is_finite()), "nonfinite V2 decode");
    let rest = decoded
        .get(context * HOP..)
        .ok_or_else(|| anyhow::anyhow!("missing decoder context"))?;
    let mut wave = rest[..want.min(rest.len())].to_vec();
    wave.resize(want, 0.0);
    let len = fade.min(want);
    for (i, x) in wave[want - len..].iter_mut().enumerate() {
        let angle = PI * (fade - len + i + 1) as f64 / fade as f64;
        *x *= (0.5 + 0.5 * angle.cos()) as f32;
    }
    for x in &mut wave {
        *x = x.clamp(-1., 1.);
    }
    Ok(wave)
}

/// Hashes cover little-endian FP32 data. Timeline offsets and fades are in
/// samples. The prefix and decoder context use 20 ms frames.
#[derive(Debug, Serialize)]
pub struct Edit {
    #[serde(flatten)]
    span: Span,
    skip: usize,
    context: usize,
    pub decoded_frames: usize,
    start: usize,
    gap: usize,
    late: usize,
    fade: usize,
    next_prefix: usize,
    flow: String,
    latent: String,
    decoded: String,
    edited: String,
}

pub struct Rendered {
    pub flow_profile: Option<super::acoustic::flow::Trace>,
    pub edit: Edit,
    pub flow_timing: Timing,
    pub flow_ms: f64,
    pub decode_timing: Timing,
    pub decode_ms: f64,
    pub edit_ms: f64,
}

pub struct Marked {
    pub samples: Vec<f32>,
    pub input: String,
    pub output: String,
    pub pad: usize,
    pub overflow: usize,
    pub wall_ms: f64,
}

pub struct Assembly {
    starts: Vec<Option<usize>>,
    directives: Option<Vec<layout::Directive>>,
    duration: Option<usize>,
    continuity: bool,
    index: usize,
    pending: Option<Span>,
    sampling: Option<Sampling>,
    pub(super) flow_output: Option<Selection>,
    tail: Vec<f32>,
    wave: Vec<f32>,
}

impl Assembly {
    /// One entry per chunk. Only the first chunk of a timed segment has a cue.
    pub fn new(starts: &[Option<f64>], duration: Option<f64>, continuity: bool) -> Result<Self> {
        ensure!(
            (1..=MAX_FRAMES).contains(&starts.len()),
            "invalid V2 chunk count"
        );
        let mut last = None;
        for &s in starts.iter().flatten() {
            ensure!(last.is_none_or(|t| s > t), "unordered V2 cues");
            last = Some(s);
        }
        ensure!(duration.is_none_or(|d| d > 0.0), "invalid V2 duration");
        Ok(Self {
            starts: starts
                .iter()
                .map(|v| v.map(samples).transpose())
                .collect::<Result<_>>()?,
            directives: None,
            duration: duration.map(samples).transpose()?,
            continuity,
            index: 0,
            pending: None,
            sampling: None,
            flow_output: None,
            tail: vec![],
            wave: vec![],
        })
    }

    /// Allocate windows and bind their starts and constraints to one utterance.
    /// The frontend still maps a leading pause onto the local phone indices.
    pub fn scheduled(
        request: &layout::Request,
        continuity: bool,
        settings: Sampling,
    ) -> Result<(Self, layout::Layout)> {
        let layout = request.allocate()?;
        let starts: Vec<_> = layout
            .chunks
            .iter()
            .map(|c| {
                if c.first {
                    layout.segments[c.seg].start
                } else {
                    None
                }
            })
            .collect();
        let mut a = Self::sampled(&starts, request.duration, continuity, settings)?;
        a.directives = Some(layout.chunks.clone());
        Ok((a, layout))
    }

    pub fn plan(&mut self, req: &Request) -> Result<Plan> {
        ensure!(
            self.index < self.starts.len() && self.pending.is_none(),
            "unexpected V2 chunk plan"
        );
        if let Some(directives) = &self.directives {
            let d = &directives[self.index];
            ensure!(
                req.fit == plan::Fit::Fill
                    && req.total == d.total
                    && (d.lead.is_none() || req.pauses.iter().any(|&(i, _)| i == 0)),
                "V2 plan disagrees with layout"
            );
        }
        let result = plan::plan(req)?;
        let span = Span::from_plan(req, &result);
        self.check_span(span)?;
        self.pending = Some(span);
        Ok(result)
    }

    fn check_span(&self, span: Span) -> Result<()> {
        ensure!(
            (2..=2 * MAX_FRAMES).contains(&span.ticks)
                && span.ticks / 2 + self.tail.len() / WIDTH <= MAX_FRAMES,
            "invalid V2 chunk length"
        );
        let start = self.wave.len().max(self.starts[self.index].unwrap_or(0));
        ensure!(
            start + span.ticks * TICK <= MAX_SEAL_SAMPLES,
            "V2 utterance exceeds watermark limit"
        );
        Ok(())
    }

    /// The only data needed outside the worker for the next known condition.
    pub fn prefix(&self) -> &[f32] {
        &self.tail
    }

    fn decoder_input(&self, z: &[f32], span: Span) -> Result<Vec<f32>> {
        ensure!(
            z.len() == self.tail.len() + span.ticks / 2 * WIDTH && z.iter().all(|v| v.is_finite()),
            "invalid V2 flow result"
        );
        // Discard the flow's predictions for known frames. The decoder sees
        // the actual end of the preceding chunk instead.
        let offset = self.tail.len().saturating_sub(CONTEXT * WIDTH);
        Ok([&self.tail[offset..], &z[self.tail.len()..]].concat())
    }

    fn append(&mut self, span: Span, z: &[f32], latent: &[f32], decoded: &[f32]) -> Result<Edit> {
        let cursor = self.wave.len();
        let cue = self.starts[self.index].unwrap_or(cursor);
        let start = cue.max(cursor);
        let skip = self.tail.len() / WIDTH;
        let context = CONTEXT.min(skip);
        let fade = span.fade();
        let y = edit(decoded, context, span.ticks * TICK, fade)?;
        self.wave.resize(start, 0.);
        self.wave.extend_from_slice(&y);
        self.index += 1;
        let continue_next = self.continuity
            && self
                .starts
                .get(self.index)
                .is_some_and(|at| at.is_none_or(|s| s <= self.wave.len()));
        let next_prefix = if continue_next {
            PREFIX.min(span.ticks / 2) & !1
        } else {
            0
        };
        self.tail.clear();
        self.tail
            .extend_from_slice(&z[z.len() - next_prefix * WIDTH..]);
        self.pending = None;
        Ok(Edit {
            span,
            skip,
            context,
            decoded_frames: latent.len() / WIDTH,
            start,
            gap: start - cursor,
            late: cursor.saturating_sub(cue),
            fade,
            next_prefix,
            flow: digest(z),
            latent: digest(latent),
            decoded: digest(decoded),
            edited: digest(&y),
        })
    }

    pub fn render(&mut self, model: &Renderer, c: &Conditions<'_>) -> Result<Rendered> {
        ensure!(self.sampling.is_none(), "expected native V2 sampling");
        self.render_conditions(model, c)
    }

    fn render_conditions(&mut self, model: &Renderer, c: &Conditions<'_>) -> Result<Rendered> {
        let span = self
            .pending
            .ok_or_else(|| anyhow::anyhow!("missing V2 chunk plan"))?;
        ensure!(
            c.scale.len() == self.tail.len() / WIDTH + span.ticks / 2
                && c.known.len() == c.scale.len() * WIDTH
                && c.known.starts_with(&self.tail)
                && c.known[self.tail.len()..].iter().all(|&x| x == 0.),
            "V2 prefix or frame count mismatch"
        );
        let flow = model.flow_for_request(
            c,
            self.flow_output
                .unwrap_or_else(|| model.default_selection()),
        )?;
        let start = Instant::now();
        let latent = self.decoder_input(&flow.values, span)?;
        let prep = start.elapsed();
        let decoded = model.decode(&latent)?;
        let start = Instant::now();
        let edit = self.append(span, &flow.values, &latent, &decoded.values)?;
        Ok(Rendered {
            edit,
            flow_profile: flow.profile,
            flow_timing: flow.timing,
            flow_ms: flow.wall_ms,
            decode_timing: decoded.timing,
            decode_ms: decoded.wall_ms,
            edit_ms: (prep + start.elapsed()).as_secs_f64() * 1000.,
        })
    }

    fn complete(&mut self) -> Result<(usize, usize)> {
        ensure!(
            self.index == self.starts.len() && self.pending.is_none(),
            "incomplete V2 utterance"
        );
        let cursor = self.wave.len();
        let want = self.duration.unwrap_or(cursor);
        self.wave.resize(want.max(cursor), 0.);
        Ok((want.saturating_sub(cursor), cursor.saturating_sub(want)))
    }

    /// Consumes the timeline. Only the complete marked waveform is returned.
    pub fn finish(self, generator: &AudioSeal) -> Result<Marked> {
        self.finish_with_seal(generator, SealThreads::Four, None)
    }

    pub(crate) fn finish_with_seal(
        mut self,
        generator: &AudioSeal,
        threads: SealThreads,
        mut profile: Option<&mut SealProfile>,
    ) -> Result<Marked> {
        let (pad, overflow) = self.complete()?;
        let input = digest(&self.wave);
        let start = Instant::now();
        let samples = generator.apply_with(&self.wave, threads, profile.as_deref_mut())?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.;
        if let Some(p) = profile {
            p.finish(wall_ms);
        }
        Ok(Marked {
            output: digest(&samples),
            samples,
            input,
            pad,
            overflow,
            wall_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::Path};

    fn span(ticks: usize) -> Span {
        Span {
            ticks,
            end: 30,
            tail: Some(30),
            total: None,
            explicit: false,
        }
    }

    #[test]
    fn trim_pad_fade_then_clip() -> Result<()> {
        let mut y = vec![0.8; HOP];
        y.extend([2., -2., 1.5, 1.0]);
        assert_eq!(edit(&y, 1, 6, 0)?, [1., -1., 1., 1., 0., 0.]);
        assert_eq!(edit(&y, 1, 4, 2)?, [1., -1., 0.75, 0.]);
        assert_eq!(edit(&y, 1, 2, 0)?, [1., -1.]);
        assert_eq!(edit(&[1.], 0, 1, 4)?, [0.]);
        assert!(edit(&[f32::NAN], 0, 1, 0).is_err());
        assert!(edit(&[], 1, 1, 0).is_err());
        Ok(())
    }

    #[test]
    fn release_and_pause_rules() {
        let mut s = span(80);
        for (ticks, fade) in [
            (19, 0),
            (20, 0),
            (21, 160),
            (29, 1440),
            (30, 1600),
            (80, 1600),
        ] {
            s.end = ticks;
            assert_eq!(s.fade(), fade);
        }
        assert_eq!(
            Span {
                explicit: true,
                ..s
            }
            .fade(),
            0
        );
        assert_eq!(
            Span {
                total: Some(80),
                ..s
            }
            .fade(),
            0
        );
        assert_eq!(Span { tail: None, ..s }.fade(), 0);
    }

    fn add(a: &mut Assembly, frames: usize, fill: f32) -> Result<Edit> {
        let s = span(2 * frames);
        a.check_span(s)?;
        let z = vec![fill; a.tail.len() + frames * WIDTH];
        let latent = a.decoder_input(&z, s)?;
        a.append(s, &z, &latent, &vec![fill; latent.len() / WIDTH * HOP])
    }

    #[test]
    fn true_context_and_short_followup() -> Result<()> {
        let mut a = Assembly::new(&[None, None, None], None, true)?;
        assert_eq!(add(&mut a, 201, 0.25)?.next_prefix, 150);
        let latent = a.decoder_input(&vec![0.5; 153 * WIDTH], span(6))?;
        assert_eq!(latent.len(), 83 * WIDTH);
        assert!(latent[..80 * WIDTH].iter().all(|&v| v == 0.25));
        assert!(latent[80 * WIDTH..].iter().all(|&v| v == 0.5));
        let e = add(&mut a, 3, 0.5)?;
        assert_eq!((e.skip, e.context, e.next_prefix), (150, 80, 2));
        assert_eq!(a.prefix(), [0.5; 2 * WIDTH]);
        assert_eq!(add(&mut a, 1, 0.)?.next_prefix, 0);
        assert_eq!(a.complete()?, (0, 0));
        Ok(())
    }

    #[test]
    fn cues_and_duration_never_truncate() -> Result<()> {
        let mut a = Assembly::new(&[Some(0.1), Some(0.2), Some(0.21)], Some(0.22), true)?;
        assert!(a.complete().is_err());
        let first = add(&mut a, 2, 0.5)?;
        assert_eq!((first.start, first.gap, first.next_prefix), (1600, 1600, 0));
        let second = add(&mut a, 3, 0.5)?;
        assert_eq!(
            (second.start, second.gap, second.next_prefix),
            (3200, 960, 2)
        );
        let last = add(&mut a, 3, 0.5)?;
        assert_eq!((last.start, last.gap, last.late), (4160, 0, 800));
        assert!(a.wave[2240..3200].iter().all(|&x| x == 0.));
        assert_eq!(a.complete()?, (0, 1600));
        assert_eq!(a.wave.len(), 5120);
        let mut b = Assembly::new(&[None, Some(0.04)], Some(0.093), true)?;
        assert_eq!(add(&mut b, 2, 0.5)?.next_prefix, 2);
        add(&mut b, 2, 0.5)?;
        assert_eq!(b.complete()?, (208, 0));
        assert!(b.wave[1280..].iter().all(|&x| x == 0.));
        Ok(())
    }

    #[test]
    fn reject_invalid_schedules_before_decode() -> Result<()> {
        assert_eq!(samples(2.5 / 16000.)?, 2);
        assert_eq!(samples(3.5 / 16000.)?, 4);
        for t in [-0.1, f64::NAN, f64::INFINITY, 20.481] {
            assert!(Assembly::new(&[Some(t)], None, true).is_err());
            assert!(Assembly::new(&[None], Some(t), false).is_err());
        }
        assert!(Assembly::new(&[], None, false).is_err());
        assert!(Assembly::new(&[None; MAX_FRAMES + 1], None, false).is_err());
        assert!(Assembly::new(&[Some(0.3), Some(0.2)], None, true).is_err());
        let a = Assembly::new(&[Some(20.48)], None, false)?;
        assert!(a.check_span(span(2)).is_err());
        let mut b = Assembly::new(&[None, None], None, false)?;
        assert_eq!(add(&mut b, MAX_FRAMES, 0.1)?.next_prefix, 0);
        assert!(b.check_span(span(2)).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "needs the local Engine capture, no weights"]
    fn join_layers() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = std::env::var_os("MAGPIE_JOIN_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join(".local/magpie-join/reference"));
        let doc: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("tests/fixtures/bluemagpie/join/reference.json"))?)?;
        let mut count = 0;
        for row in doc["cases"].as_array().unwrap() {
            let name = row["name"].as_str().unwrap();
            let starts: Vec<Option<f64>> = serde_json::from_value(row["starts"].clone())?;
            let mut a = Assembly::new(
                &starts,
                row["duration"].as_f64(),
                row["continuity"].as_bool().unwrap(),
            )?;
            let j = &row["join"];
            for (i, e) in j["chunks"].as_array().unwrap().iter().enumerate() {
                let read = |key: &str| -> Result<Vec<f32>> {
                    let b = fs::read(dir.join(format!("{name}-{i}.{key}")))?;
                    ensure!(b.len().is_multiple_of(4), "bad FP32 file");
                    Ok(b.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect())
                };
                let s: Span = serde_json::from_value(e.clone())?;
                a.check_span(s)?;
                let z = read("flow")?;
                let latent = a.decoder_input(&z, s)?;
                let edit = a.append(s, &z, &latent, &read("decoded")?)?;
                assert_eq!(serde_json::to_value(&edit)?, *e, "{name}-{i}");
                assert_eq!(digest(&read("edited")?), edit.edited);
                count += 1;
            }
            let (pad, overflow) = a.complete()?;
            assert_eq!(j["pad"], pad);
            assert_eq!(j["overflow"], overflow);
            assert_eq!(j["samples"], a.wave.len());
            assert_eq!(j["input"], digest(&a.wave));
            assert_eq!(
                j["input"],
                crate::sha256(&fs::read(dir.join(format!("{name}.input")))?)
            );
        }
        assert_eq!(count, 26);
        println!("verified {count} edits and 20 pre-mark waveforms");
        Ok(())
    }
}
