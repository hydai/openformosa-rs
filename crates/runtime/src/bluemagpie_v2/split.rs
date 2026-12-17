//! V2 phone path after markup parsing. All offsets count Unicode scalar
//! values, including combining characters. Ranges are half-open.
use super::acoustic::MAX_FRAMES;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

pub const MAX_BYTES: usize = 262_144;
// A relative span can cross many cuts. Bound the expanded result as well as
// the request so a small collection of nested marks cannot grow without limit.
pub(super) const MAX_MARKS: usize = 16_384;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Attribute {
    Dur,
    Pron,
    Say,
    Tl,
    Rate,
    Emph,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub a: usize,
    pub b: usize,
    pub attrs: Vec<Attribute>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub text: String,
    pub max_chars: usize,
    pub cues: Vec<usize>,
    pub pauses: Vec<usize>,
    pub spans: Vec<Span>,
}

#[cfg_attr(test, derive(Deserialize))]
#[derive(Debug, PartialEq, Serialize)]
pub struct Chunk {
    pub a: usize,
    pub b: usize,
    /// Index in the original list, start and end relative to this chunk.
    pub spans: Vec<(usize, usize, usize)>,
    /// Index in the original list and local character position.
    pub pauses: Vec<(usize, usize)>,
}

#[cfg_attr(test, derive(Deserialize))]
#[derive(Debug, PartialEq, Serialize)]
pub struct Split {
    pub hard: Vec<usize>,
    pub protect: Vec<(usize, usize)>,
    pub chunks: Vec<Chunk>,
}

// Mark exactly a < i < b. A prefix maximum preserves nesting and leaves
// a legal cut between two touching spans.
fn interior(n: usize, ranges: impl Iterator<Item = (usize, usize)>) -> Vec<bool> {
    let mut ends = vec![0; n + 1];
    for (a, b) in ranges {
        ends[a + 1] = ends[a + 1].max(b);
    }
    let mut through = 0;
    ends.into_iter()
        .enumerate()
        .map(|(i, b)| {
            through = through.max(b);
            i < through
        })
        .collect()
}

fn punctuation(c: char) -> Option<usize> {
    match c {
        '。' | '！' | '？' | '!' | '?' | '；' | ';' => Some(0),
        '，' | '、' | ',' | '：' | ':' => Some(1),
        _ => None,
    }
}

impl Request {
    pub fn split(&self) -> Result<Split> {
        ensure!(
            self.max_chars > 0 && self.text.len() <= MAX_BYTES,
            "invalid V2 split length"
        );
        ensure!(
            self.cues.len() <= MAX_FRAMES
                && self.spans.len() <= MAX_MARKS
                && self.pauses.len() <= MAX_MARKS,
            "too many V2 split controls"
        );
        let chars: Vec<_> = self.text.chars().collect();
        let n = chars.len();
        ensure!(
            self.spans.iter().all(|s| s.a < s.b && s.b <= n),
            "invalid V2 split span"
        );
        for positions in [&self.cues, &self.pauses] {
            ensure!(
                positions.is_sorted() && positions.last().is_none_or(|&i| i <= n),
                "invalid V2 split positions"
            );
        }

        // Cues may cut exact durations or pronunciations. Only a Tâi-lô
        // reading also suppresses a cue inside its own text.
        let tailo = interior(
            n,
            self.spans
                .iter()
                .filter(|s| s.attrs.contains(&Attribute::Tl))
                .map(|s| (s.a, s.b)),
        );
        let hard: Vec<_> = self.cues.iter().copied().filter(|&i| !tailo[i]).collect();
        let protect: Vec<_> = self
            .spans
            .iter()
            .filter(|s| {
                s.attrs.iter().any(|a| {
                    matches!(
                        a,
                        Attribute::Dur | Attribute::Pron | Attribute::Say | Attribute::Tl
                    )
                })
            })
            .map(|s| (s.a, s.b))
            .collect();
        let blocked = interior(n, protect.iter().copied());

        // Find the ends of whole punctuation runs before applying the limit.
        let mut points = [vec![], vec![]];
        for (i, &c) in chars.iter().enumerate() {
            if let Some(kind) = punctuation(c)
                && !blocked[i + 1]
                && chars.get(i + 1).copied().and_then(punctuation) != Some(kind)
            {
                points[kind].push(i + 1);
            }
        }
        let mut chunks = vec![];
        let mut a = 0;
        for end in hard.iter().copied().chain([n]) {
            while a < end {
                let mut b = end;
                if end - a > self.max_chars {
                    let limit = a + self.max_chars;
                    b = points
                        .iter()
                        .find_map(|list| {
                            let count = list.partition_point(|&i| i <= limit);
                            list[..count].last().copied().filter(|&i| i > a)
                        })
                        .unwrap_or(limit);
                    while b < end && blocked[b] {
                        b += 1;
                    }
                }
                // The fixed release tests a particular Han range and ASCII
                // alphanumerics. Keep gaps for discarded punctuation-only cuts.
                if chars[a..b]
                    .iter()
                    .any(|c| matches!(c, '一'..='鿿') || c.is_ascii_alphanumeric())
                {
                    ensure!(chunks.len() < MAX_FRAMES, "too many V2 speech chunks");
                    chunks.push(Chunk {
                        a,
                        b,
                        spans: vec![],
                        pauses: vec![],
                    });
                }
                a = b;
            }
        }
        self.annotate(&mut chunks)?;
        Ok(Split {
            hard,
            protect,
            chunks,
        })
    }

    fn annotate(&self, chunks: &mut [Chunk]) -> Result<()> {
        let mut count = 0;
        for (i, s) in self.spans.iter().enumerate() {
            let first = chunks.partition_point(|c| c.b <= s.a);
            for c in chunks[first..].iter_mut().take_while(|c| c.a < s.b) {
                count += 1;
                ensure!(count <= MAX_MARKS, "too many V2 local spans");
                c.spans
                    .push((i, s.a.saturating_sub(c.a), s.b.min(c.b) - c.a));
            }
        }
        // At a shared boundary the previous chunk owns the pause. A pause
        // at zero is kept only when the first surviving chunk starts there.
        for (i, &p) in self.pauses.iter().enumerate() {
            let index = chunks.partition_point(|c| c.b < p);
            if let Some(c) = chunks.get_mut(index)
                && (p > c.a || (p == 0 && c.a == 0))
            {
                c.pauses.push((i, p - c.a));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(text: &str, max_chars: usize) -> Request {
        Request {
            text: text.into(),
            max_chars,
            cues: vec![],
            pauses: vec![],
            spans: vec![],
        }
    }

    #[test]
    fn release_cuts_and_local_controls() -> Result<()> {
        #[derive(Deserialize)]
        struct Probe {
            name: String,
            request: Request,
            split: Split,
        }
        let cases: Vec<Probe> = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/bluemagpie/split/probes.json"
        ))?;
        assert_eq!(cases.len(), 28);
        for p in cases {
            assert_eq!(p.request.split()?, p.split, "{}", p.name);
        }
        println!("28 pinned split probes OK");
        Ok(())
    }

    #[test]
    fn invalid_ranges_and_limits() {
        assert!(plain("甲", 0).split().is_err());
        assert!(
            plain(&"a".repeat(MAX_BYTES + 1), usize::MAX)
                .split()
                .is_err()
        );
        assert!(plain(&"a".repeat(MAX_FRAMES + 1), 1).split().is_err());
        for (a, b) in [(0, 0), (1, 0), (0, 3), (usize::MAX, usize::MAX)] {
            let mut p = plain("甲乙", 1);
            p.spans.push(Span {
                a,
                b,
                attrs: vec![],
            });
            assert!(p.split().is_err());
        }
        for v in [vec![1, 0], vec![2], vec![usize::MAX]] {
            let mut p = plain("甲", 1);
            p.cues = v;
            assert!(p.split().is_err());
            p.pauses = std::mem::take(&mut p.cues);
            assert!(p.split().is_err());
        }
    }

    #[test]
    fn bound_expansion_and_filter_before_counting() -> Result<()> {
        let mut p = plain(&"a".repeat(MAX_FRAMES), 1);
        assert_eq!(p.split()?.chunks.len(), MAX_FRAMES);
        p.spans = (0..=MAX_MARKS / MAX_FRAMES)
            .map(|_| Span {
                a: 0,
                b: MAX_FRAMES,
                attrs: vec![Attribute::Rate],
            })
            .collect();
        assert!(p.split().is_err());
        assert!(
            plain(&"！".repeat(2 * MAX_FRAMES), 1)
                .split()?
                .chunks
                .is_empty()
        );
        assert_eq!(plain("𠀀甲", usize::MAX).split()?.chunks[0].b, 2);
        Ok(())
    }
}
