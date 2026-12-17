//! Time windows for V2 offline synthesis. Offsets are Unicode scalar indices
//! in normalized text. Only the first chunk of a window has a start time.
use super::acoustic::{MAX_FRAMES, MAX_SEAL_SAMPLES};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Fit {
    Auto,
    Fill,
    Max,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chunk {
    pub a: usize,
    pub b: usize,
    /// Ticks after natural planning and even padding, before cue controls.
    pub natural: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub length: usize,
    pub chunks: Vec<Chunk>,
    /// Position, start seconds, optional explicit end seconds.
    pub cues: Vec<(usize, f64, Option<f64>)>,
    pub duration: Option<f64>,
    pub fit: Fit,
}

#[cfg_attr(test, derive(Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Directive {
    pub seg: usize,
    pub first: bool,
    /// None keeps natural timing. Zero still requests a constrained plan.
    pub total: Option<usize>,
    /// Default leading pause in ticks. Explicit pauses take precedence.
    pub lead: Option<usize>,
}

#[cfg_attr(test, derive(Deserialize))]
#[derive(Debug, Serialize, PartialEq)]
pub struct Segment {
    pub pos: usize,
    pub start: Option<f64>,
    pub window: Option<f64>,
    pub natural: f64,
}

#[cfg_attr(test, derive(Deserialize))]
#[derive(Debug, Serialize, PartialEq)]
pub struct Layout {
    pub chunks: Vec<Directive>,
    pub segments: Vec<Segment>,
}

impl Request {
    fn validate(&self) -> Result<()> {
        let time = |t: f64| (0.0..=MAX_SEAL_SAMPLES as f64 / 16000.0).contains(&t);
        ensure!(
            (1..=MAX_FRAMES).contains(&self.chunks.len()) && self.cues.len() <= MAX_FRAMES,
            "invalid V2 layout size"
        );
        ensure!(
            self.duration.is_none_or(|s| s > 0.0 && time(s)),
            "invalid V2 layout duration"
        );
        let mut last = 0;
        for c in &self.chunks {
            ensure!(
                last <= c.a && c.a < c.b && c.b <= self.length,
                "invalid V2 chunk offsets"
            );
            ensure!(
                (2..=2 * MAX_FRAMES).contains(&c.natural) && c.natural.is_multiple_of(2),
                "invalid V2 natural ticks"
            );
            last = c.b;
        }
        let mut prev = None;
        for &(pos, start, end) in &self.cues {
            ensure!(
                pos <= self.length
                    && time(start)
                    && end.is_none_or(|s| time(s) && s > start)
                    && prev.is_none_or(|(p, t)| pos >= p && start > t),
                "invalid V2 layout cue"
            );
            prev = Some((pos, start));
        }
        Ok(())
    }

    pub fn allocate(&self) -> Result<Layout> {
        self.validate()?;
        let mut segments = Vec::with_capacity(self.cues.len() + 1);
        let timed = !self.cues.is_empty() || self.duration.is_some();
        if self.cues.first().is_none_or(|c| c.0 > self.chunks[0].a) {
            segments.push(Segment {
                pos: 0,
                start: timed.then_some(0.0),
                window: self.cues.first().map(|c| c.1).or(self.duration),
                natural: 0.0,
            });
        }
        for (j, &(pos, start, end)) in self.cues.iter().enumerate() {
            let stop = end
                .or_else(|| self.cues.get(j + 1).map(|c| c.1))
                .or(self.duration);
            ensure!(stop.is_none_or(|s| s >= start), "negative V2 window");
            segments.push(Segment {
                pos,
                start: Some(start),
                window: stop.map(|s| s - start),
                natural: 0.0,
            });
        }

        // The next cue owns all chunks starting at or beyond its position.
        // Adjacent cues at a single offset leave earlier windows empty.
        let mut chunks = Vec::with_capacity(self.chunks.len());
        for j in 0..segments.len() {
            let begin = chunks.len();
            let end = segments.get(j + 1).map_or(self.chunks.len(), |next| {
                begin + self.chunks[begin..].partition_point(|c| c.a < next.pos)
            });
            let group = &self.chunks[begin..end];
            let nat = group.iter().map(|c| c.natural).sum::<usize>();
            let segment = &mut segments[j];
            segment.natural = nat as f64 / 100.0;
            if group.is_empty() {
                continue;
            }
            let target = segment
                .window
                .map(|s| (s * 100.0).round_ties_even() as usize)
                .filter(|&w| {
                    nat > w
                        || self.fit == Fit::Fill
                        || (self.fit == Fit::Auto
                            && (self.cues.is_empty() || nat as f64 >= 0.8 * w as f64))
                });
            // Only the remaining budget is rounded down. Each non-final share
            // uses the original (possibly odd) window and ties-to-even.
            let mut left = target.map(|w| w & !1);
            for (k, c) in group.iter().enumerate() {
                let total = if k + 1 == group.len() {
                    left
                } else if let Some(w) = target {
                    let share =
                        ((w * c.natural) as f64 / nat as f64 / 2.0).round_ties_even() as usize * 2;
                    left = left.and_then(|n| n.checked_sub(share));
                    ensure!(left.is_some(), "negative V2 window remainder");
                    Some(share)
                } else {
                    None
                };
                chunks.push(Directive {
                    seg: j,
                    first: k == 0,
                    total,
                    lead: (k == 0 && !self.cues.is_empty()).then_some(3),
                });
            }
        }
        Ok(Layout { chunks, segments })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bluemagpie_v2::assembly::{Assembly, Sampling};

    fn example(natural: &[usize]) -> Request {
        Request {
            length: natural.len(),
            chunks: natural
                .iter()
                .enumerate()
                .map(|(i, &natural)| Chunk {
                    a: i,
                    b: i + 1,
                    natural,
                })
                .collect(),
            cues: vec![],
            duration: Some(1.),
            fit: Fit::Auto,
        }
    }

    #[test]
    fn pinned_layouts() -> Result<()> {
        #[derive(Deserialize)]
        struct Case {
            name: String,
            layout_request: Request,
            layout: Layout,
        }
        #[derive(Deserialize)]
        struct Capture {
            probes: Vec<Case>,
            cases: Vec<Case>,
        }
        let doc: Capture = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/bluemagpie/layout/reference.json"
        ))?;
        assert_eq!((doc.probes.len(), doc.cases.len()), (20, 29));
        for c in doc.probes.into_iter().chain(doc.cases) {
            let (_, result) =
                Assembly::scheduled(&c.layout_request, true, Sampling::new(17, 8, 2.5, true)?)?;
            assert_eq!(result, c.layout, "{}", c.name);
        }
        println!("20 probes and 29 pinned speech layouts OK");
        Ok(())
    }

    #[test]
    fn round_shares_and_keep_even_remainder() -> Result<()> {
        let totals = |q: Request| -> Result<Vec<_>> {
            Ok(q.allocate()?.chunks.iter().map(|c| c.total).collect())
        };
        // 2.5, 7.5, 7.5 frames round to 2, 8, 8. The last chunk takes the balance.
        assert_eq!(
            totals(example(&[10, 30, 30, 130]))?,
            [Some(4), Some(16), Some(16), Some(64)]
        );
        let mut q = example(&[6, 6, 6, 2]);
        q.duration = Some(0.04);
        assert!(q.allocate().is_err());
        q.duration = Some(0.01);
        assert_eq!(totals(q)?, [Some(0); 4]);
        Ok(())
    }

    #[test]
    fn reject_invalid_offsets_times_and_lengths() {
        for natural in [0, 1, 9, 2050, usize::MAX] {
            assert!(example(&[natural]).allocate().is_err());
        }
        assert!(example(&[]).allocate().is_err());
        assert!(example(&[2; MAX_FRAMES + 1]).allocate().is_err());
        for seconds in [0., -1., f64::NAN, f64::INFINITY, 20.481] {
            let mut q = example(&[80]);
            q.duration = Some(seconds);
            assert!(q.allocate().is_err());
        }
        for cue in [
            (0, 0.4, None),
            (1, 0.1, None),
            (3, 0.8, None),
            (2, 0.6, Some(0.5)),
            (2, 0.7, Some(f64::NAN)),
            (2, 1.1, None),
        ] {
            let mut q = example(&[40, 40]);
            q.cues = vec![(1, 0.2, None), cue];
            assert!(q.allocate().is_err());
        }
        for (a, b) in [(0, 2), (1, 1), (1, 3)] {
            let mut q = example(&[40, 40]);
            q.chunks[1] = Chunk { a, b, natural: 40 };
            assert!(q.allocate().is_err());
        }
    }

    #[test]
    fn assembly_binds_total_and_accepts_explicit_lead() -> Result<()> {
        let mut q = example(&[90]);
        q.cues.push((0, 0., None));
        let (mut a, _) = Assembly::scheduled(&q, false, Sampling::new(17, 8, 2.5, true)?)?;
        let mut p: crate::bluemagpie_v2::plan::Request = serde_json::from_str(
            r#"{"natural":[50],"pause":[0,0],"elasticity":[1.0],"punct":[false],"spans":[],"pauses":[],"total":100,"fit":"fill","edge":3,"tail":null}"#,
        )?;
        assert!(a.plan(&p).is_err());
        p.pauses.push((0, 40));
        p.total = None;
        assert!(a.plan(&p).is_err());
        p.total = Some(100);
        assert_eq!(a.plan(&p)?.p[0], 40);
        Ok(())
    }
}
