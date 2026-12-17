//! Per-utterance state for the natural timing pass and scheduled rendering.
//! No text, timing or score state rows cross the worker boundary.
use super::{Request, Tables, resident::Speaker};
use crate::{
    HIDDEN, Timing,
    bluemagpie_v2::{
        Encoder,
        acoustic::{
            English, MAX_FRAMES, NumberHead, Renderer, ScoreInput, TimingInput, Unit, VOICE_SIZE,
        },
        assembly::{Assembly, Sampled, digest},
        layout, plan,
        synthesis::profile::{ChunkProfile, lap},
    },
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{HashSet, VecDeque},
    path::Path,
    time::Instant,
};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

#[derive(Default)]
struct Cache(VecDeque<(Vec<u32>, Vec<f32>)>);

impl Cache {
    fn rows<'a>(
        &'a mut self,
        encoder: &Encoder,
        ids: &[u32],
        head: Option<&mut NumberHead>,
        window: crate::ops::WindowSink<'_>,
        first: Option<&mut crate::graph::FirstLayer>,
    ) -> Result<(&'a [f32], Timing, &'static str)> {
        // At most 16 x 1,024 x 1,536 FP32 values. Evicted prompts can be
        // regenerated on the second pass without retaining unbounded tensors.
        let (values, timing, source) = if let Some(i) = self.0.iter().position(|(k, _)| k == ids) {
            (self.0.remove(i).unwrap().1, Timing::default(), "cache")
        } else if let Some(rows) = head.and_then(|h| h.take_states(ids)) {
            (rows, Timing::default(), "head")
        } else {
            let (v, t) = encoder.states_with_window(ids, first, window)?;
            (v, t, "encoder")
        };
        if self.0.len() == 16 {
            self.0.pop_front();
        }
        self.0.push_back((ids.to_vec(), values));
        Ok((&self.0.back().unwrap().1, timing, source))
    }
}

struct Chunk {
    length: usize,
    natural: usize,
    ids: Vec<u32>,
    prefix: usize,
    token: Vec<usize>,
    rows: Vec<(usize, usize)>,
    request: plan::Request,
    trace: bool,
}

fn row(states: &[f32], token: usize) -> &[f32] {
    &states[token * HIDDEN..(token + 1) * HIDDEN]
}

impl Chunk {
    fn score(&self, plan: &plan::Plan, states: &[f32]) -> (Vec<Unit>, Vec<f32>) {
        let n = self.token.len();
        let mut units = Vec::with_capacity(2 * n + 1);
        let mut data = Vec::with_capacity((2 * n + 1) * HIDDEN);
        let mut add = |phone, language, ticks, stress, token| {
            if ticks > 0 {
                units.push(Unit {
                    phone,
                    language,
                    ticks,
                    stress,
                });
                data.extend_from_slice(row(states, token));
            }
        };
        add(1, 1, plan.p[0], 0, self.prefix);
        for (k, &(phone, language)) in self.rows.iter().enumerate() {
            let token = self.token[k];
            add(phone, language, plan.d[k], plan.stress[k] as usize, token);
            let odd = if k + 1 == n { plan.ticks % 2 } else { 0 };
            add(1, 1, plan.p[k + 1] + odd, 0, token);
        }
        (units, data)
    }
}

pub struct Bindings {
    tables: Tables,
    vowels: HashSet<String>,
    chunks: VecDeque<Chunk>,
    cache: Cache,
    voice: Vec<f32>,
    scheduled: bool,
}

pub struct BoundRender {
    pub sampled: Sampled,
    pub plan: plan::Plan,
    pub units: usize,
    pub trace: Option<Value>,
    pub reencoded: bool,
}

enum Report<'a> {
    Worker(bool),
    Local(
        Option<&'a mut ChunkProfile>,
        Option<&'a mut crate::graph::FirstLayer>,
    ),
}

impl Bindings {
    pub fn load(dir: &Path) -> Result<Self> {
        let tables = Tables::load(dir)?;
        let vowels = tables.vowels();
        ensure!(vowels.len() == 130, "wrong V2 vowel count");
        Ok(Self {
            tables,
            vowels,
            chunks: VecDeque::new(),
            cache: Cache::default(),
            voice: vec![],
            scheduled: false,
        })
    }

    pub fn clear(&mut self) {
        self.cache.0.clear();
        self.chunks.clear();
        self.voice.clear();
        self.scheduled = false;
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn prepare(
        &mut self,
        req: Request,
        voice: &[f32],
        encoder: &Encoder,
        renderer: &Renderer,
        readers: (&mut NumberHead, &mut English),
        trace: bool,
    ) -> Result<Value> {
        self.prepare_inner(
            req,
            Speaker::Ready(voice),
            encoder,
            renderer,
            readers,
            Report::Worker(trace),
        )?
        .1
        .context("missing V2 worker report")
    }

    // The in-process path needs the duration only. Do not hash encoder states
    // or serialize the entire prediction, plan and alignment on every chunk.
    pub(crate) fn prepare_local(
        &mut self,
        req: Request,
        voice: Speaker<'_, '_>,
        encoder: &Encoder,
        renderer: &Renderer,
        readers: (&mut NumberHead, &mut English),
        probe: (
            Option<&mut ChunkProfile>,
            Option<&mut crate::graph::FirstLayer>,
        ),
    ) -> Result<usize> {
        Ok(self
            .prepare_inner(
                req,
                voice,
                encoder,
                renderer,
                readers,
                Report::Local(probe.0, probe.1),
            )?
            .0)
    }

    fn prepare_inner(
        &mut self,
        mut req: Request,
        voice: Speaker<'_, '_>,
        encoder: &Encoder,
        renderer: &Renderer,
        readers: (&mut NumberHead, &mut English),
        output: Report<'_>,
    ) -> Result<(usize, Option<Value>)> {
        let (report, mut profile, first) = match output {
            Report::Worker(trace) => (Some(trace), None, None),
            Report::Local(profile, first) => (None, profile, first),
        };
        let trace = report == Some(true);
        let stored = &self.voice;
        let valid = |v: &[f32]| {
            v.len() == VOICE_SIZE
                && v.iter().all(|x| x.is_finite())
                && (stored.is_empty() || v == stored)
        };
        ensure!(
            !self.scheduled
                && self.chunks.len() < MAX_FRAMES
                && match &voice {
                    Speaker::Ready(v) => valid(v),
                    Speaker::Pending { .. } => stored.is_empty() && self.chunks.is_empty(),
                },
            "invalid V2 binding session"
        );
        let start = Instant::now();
        let (a, readings) = req.align(encoder, readers.1, &self.tables, &self.vowels)?;
        let bind_ms = ms(start);
        let mut encode = Instant::now();
        let window = profile.as_deref_mut().map(|p| &mut p.text_window);
        let (states, timing, source) =
            self.cache
                .rows(encoder, &a.ids, Some(readers.0), window, first)?;
        if let Some(p) = profile.as_deref_mut() {
            p.align_ms = bind_ms;
            p.text_ms = lap(&mut encode);
            p.text_command = timing;
            p.text_source = source;
            p.tokens = a.ids.len();
        }
        let text = report.map(|_| {
            json!({"tokens":a.ids.len(),"count":states.len(),"sha256":digest(states),
            "timing":timing,"wall_ms":ms(encode),"head_reuse":source=="head","source":source})
        });
        // Only duration prediction needs the speaker. Wait here after
        // Barbet has finished, including any reuse from the number head.
        let pending = matches!(voice, Speaker::Pending { .. });
        let (voice, work_ms) = voice.resolve(&req)?;
        ensure!(!pending || valid(voice), "invalid V2 background voice");
        if let Some(p) = profile.as_deref_mut() {
            p.background_voice_ms = work_ms;
            p.voice_ms += lap(&mut encode);
        }
        let mut features = vec![0.; HIDDEN]; // BOS is always zero in the timing network.
        for &i in &a.token {
            features.extend_from_slice(row(states, i));
        }
        let r = renderer.predict_with_window(
            &TimingInput {
                ids: &a.timing_ids,
                ends: &a.ends,
                states: &features,
                speaker: &voice[..192],
            },
            false,
            profile.as_deref_mut().map(|p| &mut p.predict_window),
        )?;
        if let Some(p) = profile.as_deref_mut() {
            p.predict_ms = lap(&mut encode);
            p.predict_command = r.timing;
            p.positions = r.duration.len();
        }
        let prediction = report.map(|_| json!({"positions":r.duration.len(),"duration":r.duration,"pause":r.pause,"d":r.raw_duration,
            "logits_sha256":digest(&r.logits),"timing":r.timing,"wall_ms":r.wall_ms,"speaker_sha256":digest(&voice[..192])}));
        let request = req.timeline(&a, &self.tables, &r.duration, &r.pause)?;
        let natural = plan::plan(&request)?;
        let ticks = natural.ticks + natural.ticks % 2;
        let result = report.map(|_| {
        let mut result = json!({"ticks":ticks,"text":text,"prediction":prediction,"plan":natural,
            "binding":{"bind_ms":bind_ms, "words":req.frontend.words.len(), "phones":a.phones.len(), "readings":readings}});
        if trace {
            result["alignment"] = json!(a);
            result["alignment"]["states_sha256"] = json!(digest(&features));
        }
        result
        });
        let rows = a
            .phones
            .iter()
            .map(|p| {
                (
                    self.tables.score[p],
                    if p.starts_with("nan_") {
                        2
                    } else if p.starts_with("en_") {
                        3
                    } else {
                        1
                    },
                )
            })
            .collect();
        if self.voice.is_empty() {
            self.voice.extend_from_slice(voice);
        }
        self.chunks.push_back(Chunk {
            length: req.text.chars().count(),
            natural: ticks,
            ids: a.ids,
            prefix: a.prefix,
            token: a.token,
            rows,
            request,
            trace,
        });
        if let Some(p) = profile {
            p.timeline_ms = ms(encode);
        }
        Ok((ticks, result))
    }

    pub fn schedule(&mut self, req: &layout::Request, layout: &layout::Layout) -> Result<()> {
        ensure!(
            !self.scheduled
                && !self.is_empty()
                && self.chunks.len() == req.chunks.len()
                && self.chunks.len() == layout.chunks.len(),
            "wrong number of bound chunks"
        );
        for ((chunk, c), d) in self.chunks.iter_mut().zip(&req.chunks).zip(&layout.chunks) {
            ensure!(
                c.b.checked_sub(c.a) == Some(chunk.length) && chunk.natural == c.natural,
                "bound chunk layout drift"
            );
            chunk.request.total = d.total;
            if let Some(lead) = d.lead
                && !chunk.request.pauses.iter().any(|&(i, _)| i == 0)
            {
                chunk.request.pauses.push((0, lead));
            }
        }
        self.scheduled = true;
        Ok(())
    }

    pub fn render_next(
        &mut self,
        encoder: &Encoder,
        renderer: &Renderer,
        assembly: &mut Assembly,
    ) -> Result<BoundRender> {
        ensure!(self.scheduled, "unscheduled V2 binding");
        let c = self.chunks.pop_front().context("missing bound chunk")?;
        let plan = assembly.plan(&c.request)?;
        let (states, _, source) = self.cache.rows(encoder, &c.ids, None, None, None)?;
        let (units, data) = c.score(&plan, states);
        let trace = c.trace.then(|| json!({
            "units":units.iter().map(|u| [u.phone,u.language,u.ticks,u.stress]).collect::<Vec<_>>(),
            "states_sha256":digest(&data)
        }));
        let sampled = assembly.render_units(
            renderer,
            &ScoreInput {
                units: &units,
                states: &data,
                voice: &self.voice,
            },
        )?;
        Ok(BoundRender {
            sampled,
            plan,
            units: units.len(),
            trace,
            reencoded: source == "encoder",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_uses_prefix_then_left_phone_and_final_odd_tick() -> Result<()> {
        let request: plan::Request = serde_json::from_value(json!({
            "natural":[3,3], "pause":[2,1,0], "elasticity":[1.,1.], "punct":[false,false],
            "spans":[], "pauses":[], "fit":"fill", "edge":3
        }))?;
        let chunk = Chunk {
            length: 2,
            natural: 10,
            ids: vec![10, 11, 12, 13],
            prefix: 1,
            token: vec![2, 3],
            rows: vec![(9, 1), (8, 3)],
            request,
            trace: false,
        };
        let plan = plan::Plan {
            d: vec![3, 3],
            p: vec![2, 1, 0],
            stress: vec![0, 2],
            failed_spans: vec![],
            failed_total: false,
            ticks: 9,
            natural_ticks: 9,
        };
        let states: Vec<_> = (0..4).flat_map(|i| vec![i as f32; HIDDEN]).collect();
        let (units, data) = chunk.score(&plan, &states);
        assert_eq!(
            units.iter().map(|u| u.phone).collect::<Vec<_>>(),
            [1, 9, 1, 8, 1]
        );
        assert_eq!(
            units.iter().map(|u| u.ticks).collect::<Vec<_>>(),
            [2, 3, 1, 3, 1]
        );
        assert_eq!(units[3].stress, 2);
        assert_eq!(units[4].stress, 0);
        assert_eq!(
            data.as_chunks::<HIDDEN>()
                .0
                .iter()
                .map(|v| v[0])
                .collect::<Vec<_>>(),
            [1., 2., 2., 3., 3.]
        );
        Ok(())
    }
}
