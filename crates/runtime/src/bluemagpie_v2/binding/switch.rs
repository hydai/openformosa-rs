//! Mixed Mandarin/English frontend for the pinned V2 release.
//! All offsets are Unicode scalar positions. Only unclaimed segments and
//! readings missing from the export are offered to the Mandarin frontend.
mod selection;
mod taiwanese;
pub use selection::{IntegerPlan, NativePku, PkuRules, Selector};
pub(crate) use taiwanese::{LanguageData, Taiwanese};

/// In-process equivalent of the optional pronunciation callback.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Pronunciations {
    pub syllables: Vec<Reading>,
    pub integers: Vec<Vec<String>>,
    pub oov: Vec<Vec<String>>,
}

use super::{Encoder, English, Frontend, MAX_FRAMES, Mark, PREFIX, Request, Span, Word, covered};
use crate::bluemagpie_v2::{markup, split};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    fs,
    path::Path,
};

type Reading = (Vec<String>, Option<char>);
type Override = (usize, usize, Vec<String>);

pub struct CodeSwitch {
    readings: HashMap<String, Reading>,
    cache: Segments,
}

#[derive(Default)]
struct Segments(VecDeque<(String, Vec<Entry>)>);

impl Segments {
    // Cache only relative words from this worker's fixed Mandarin reader.
    // Large segments and all timing, voice and token state stay out of it.
    fn lookup(&self, text: &str) -> Option<&[Entry]> {
        self.0
            .iter()
            .rev()
            .find(|(s, _)| s == text)
            .map(|(_, v)| v.as_slice())
    }

    fn insert(&mut self, text: String, words: Vec<Entry>) {
        if text.len() > 1024
            || words.len() > 128
            || words.iter().map(|w| w.phones.len()).sum::<usize>() > 512
            || words.iter().any(|w| {
                w.phones.len() > 128
                    || w.phones.iter().any(|s| s.len() > 64)
                    || w.word.as_ref().is_some_and(|s| s.len() > 1024)
            })
        {
            return;
        }
        if self.0.len() == 128 {
            self.0.pop_front();
        }
        self.0.push_back((text, words));
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    text: String,
    overrides: Vec<Override>,
    #[serde(default)]
    no_lm_subst: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inline {
    input: Input,
    spans: Vec<Mark>,
    pauses: Vec<(usize, usize)>,
    tail: Option<usize>,
    #[serde(skip)]
    readings: Vec<(usize, usize, String)>,
}

impl Inline {
    /// Split offsets are scalar positions. Preserve clipping and the preceding
    /// chunk's ownership of a pause at a cut, as in the pinned control parser.
    pub(crate) fn from_chunk(
        chars: &[char],
        controls: &markup::Controls,
        chunk: &split::Chunk,
    ) -> Result<Self> {
        let mut overrides = vec![];
        let mut readings = vec![];
        let mut spans = vec![];
        let ticks = |seconds: f64| (seconds * 100.).round_ties_even() as usize;
        for &(i, a, b) in &chunk.spans {
            let span = &controls.spans[i];
            if let Some(tl) = &span.tl {
                readings.push((a, b, tl.clone()));
            }
            if let Some(pron) = &span.pron {
                overrides.push((a, b, pron.clone()));
            }
            if span.dur.is_some() || span.rate.is_some() || span.emph != 0 {
                spans.push(Mark {
                    a,
                    b,
                    ticks: span.dur.map(ticks),
                    rate: span.rate.unwrap_or(1.),
                    emph: span.emph,
                });
            }
        }
        Ok(Self {
            input: Input {
                text: chars[chunk.a..chunk.b].iter().collect(),
                overrides,
                no_lm_subst: false,
            },
            spans,
            pauses: chunk
                .pauses
                .iter()
                .map(|&(i, pos)| (pos, ticks(controls.pauses[i].1)))
                .collect(),
            tail: Some(30),
            readings,
        })
    }
}

#[derive(Default, Serialize)]
pub struct Mandarin {
    segments: Vec<String>,
    syllables: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    span: Span,
    word: Option<String>,
    n_candidates: usize,
    phones: Vec<String>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answers {
    segments: Vec<Vec<Entry>>,
    #[serde(skip)]
    selection: Option<selection::Counts>,
    #[serde(skip)]
    tokenizer: Option<[usize; 3]>,
    syllables: Vec<Reading>,
}

#[derive(Debug, PartialEq)]
enum Piece {
    Gap,
    English,
    Forced(Vec<String>),
}

fn key(s: &str) -> String {
    let mut k = s.replace('v', "ü").replace("u:", "ü");
    if k.ends_with('0') {
        k.pop();
        k.push('5');
    }
    k
}

fn pieces(text: &[char], mut overrides: Vec<Override>) -> Result<Vec<(Span, Piece)>> {
    overrides.sort_by_key(|o| o.0);
    let mut cursor = 0;
    let mut count = 0;
    for (a, b, syllables) in &overrides {
        count += syllables.len();
        ensure!(
            cursor <= *a
                && a < b
                && *b <= text.len()
                && count < MAX_FRAMES
                && !syllables.is_empty()
                && syllables
                    .iter()
                    .all(|s| !s.is_empty() && markup::pronunciation(s)),
            "invalid pronunciation override"
        );
        cursor = *b;
    }
    let mut picked = Vec::new();
    let mut i = 0;
    let mut forced = overrides.iter().peekable();
    while i < text.len() {
        if !text[i].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let a = i;
        i += 1;
        while i < text.len() && (text[i].is_ascii_alphabetic() || text[i] == '\'') {
            i += 1;
        }
        // An override touching any part of a Latin match suppresses the
        // entire match. Residual letters go through Mandarin as in V2.
        while forced.next_if(|o| o.1 <= a).is_some() {}
        if forced.peek().is_none_or(|o| o.0 >= i) {
            ensure!(
                i - a <= 128 && picked.len() < MAX_FRAMES,
                "Latin input limit"
            );
            picked.push(((a, i), Piece::English));
        }
    }
    picked.extend(
        overrides
            .into_iter()
            .map(|(a, b, s)| ((a, b), Piece::Forced(s))),
    );
    picked.sort_by_key(|p| p.0.0);
    let mut result = Vec::new();
    cursor = 0;
    for ((a, b), piece) in picked
        .into_iter()
        .chain([((text.len(), text.len()), Piece::Gap)])
    {
        if text[cursor..a]
            .iter()
            .any(|&c| !" \t\n\r.,!?，。！？、".contains(c))
        {
            result.push(((cursor, a), Piece::Gap));
        }
        if a < b {
            result.push(((a, b), piece));
        }
        cursor = b;
    }
    Ok(result)
}

impl Answers {
    fn validate(&self, question: &Mandarin) -> Result<()> {
        ensure!(
            self.segments.len() == question.segments.len()
                && self.syllables.len() == question.syllables.len(),
            "wrong Mandarin answer count"
        );
        let valid = |p: &[String]| {
            !p.is_empty()
                && p.len() < MAX_FRAMES
                && p.iter().all(|s| {
                    !s.is_empty()
                        && s != super::SIL
                        && !s.starts_with("en_")
                        && !s.starts_with("nan_")
                })
        };
        for (words, segment) in self.segments.iter().zip(&question.segments) {
            let n = segment.chars().count();
            let mut cursor = 0;
            for w in words {
                let (a, b) = w.span;
                ensure!(
                    cursor <= a && a < b && b <= n && w.n_candidates > 0 && valid(&w.phones),
                    "invalid Mandarin word"
                );
                cursor = b;
            }
        }
        ensure!(
            self.syllables.iter().all(|(p, _)| valid(p)),
            "invalid Mandarin reading"
        );
        Ok(())
    }
}

impl CodeSwitch {
    pub fn load(dir: &Path) -> Result<Self> {
        let expected: Value = serde_json::from_str(include_str!(
            "../../../../../references/bluemagpie-v2-switch.json"
        ))?;
        let path = dir.join("tables.json");
        ensure!(
            fs::metadata(&path)?.len() == expected["bytes"],
            "wrong reading table size"
        );
        let raw = fs::read(path)?;
        ensure!(
            crate::sha256(&raw) == expected["sha256"],
            "wrong reading table digest"
        );
        let tables = Self {
            readings: serde_json::from_slice(&raw)?,
            cache: Segments::default(),
        };
        ensure!(
            tables.readings.len() == expected["entries"],
            "wrong reading count"
        );
        Ok(tables)
    }

    fn prepare(
        &mut self,
        input: &Input,
        rewrite: bool,
        encoder: &Encoder,
        english: &English,
        mandarin: impl FnOnce(&Mandarin) -> Result<Answers>,
    ) -> Result<(Frontend, tokenizers::Encoding, Value)> {
        ensure!(
            !input.text.is_empty() && input.text.len() <= split::MAX_BYTES,
            "invalid mixed text"
        );
        let text: Vec<_> = input
            .text
            .chars()
            .map(|c| if rewrite && c == '唸' { '念' } else { c })
            .collect();
        let runs = pieces(&text, input.overrides.clone())?;
        let mut q = Mandarin::default();
        let mut gaps = Vec::new();
        let mut latin = 0;
        let mut forced = 0;
        for &((a, b), ref part) in &runs {
            match part {
                Piece::Gap => {
                    let segment: String = text[a..b].iter().collect();
                    let cached = self.cache.lookup(&segment);
                    if cached.is_none() {
                        q.segments.push(segment);
                    }
                    gaps.push(cached);
                }
                Piece::English => latin += 1,
                Piece::Forced(s) => {
                    forced += 1;
                    q.syllables.extend(
                        s.iter()
                            .filter(|s| !self.readings.contains_key(&key(s)))
                            .cloned(),
                    );
                }
            }
        }
        let answers = if q.segments.is_empty() && q.syllables.is_empty() {
            Answers::default()
        } else {
            mandarin(&q)?
        };
        answers.validate(&q)?;
        let cached = gaps.len() - q.segments.len();
        let mut gaps = gaps.into_iter();
        let mut segments = answers.segments.iter();
        let mut readings = answers.syllables.iter();
        let mut lm = text.clone();
        let mut words = vec![];
        let mut substituted = 0;
        let mut mandarin_phones = 0;
        for ((a, b), part) in runs {
            let mut word = Word {
                span: (a, b),
                n_candidates: Some(1),
                ..Word::default()
            };
            match part {
                Piece::Gap => {
                    let entries = match gaps.next().context("missing gap")? {
                        Some(v) => v,
                        None => segments.next().context("missing segment")?,
                    };
                    ensure!(
                        entries.len() + words.len() < MAX_FRAMES,
                        "too many Mandarin words"
                    );
                    for entry in entries {
                        mandarin_phones += entry.phones.len();
                        ensure!(mandarin_phones < MAX_FRAMES, "too many Mandarin phones");
                        words.push(Word {
                            span: (a + entry.span.0, a + entry.span.1),
                            phones: entry.phones.clone(),
                            n_candidates: Some(entry.n_candidates),
                            word: entry.word.clone(),
                            ..Word::default()
                        });
                    }
                    continue;
                }
                Piece::English => {
                    let raw: String = text[a..b].iter().collect();
                    let (phones, how) = english.frontend(&raw)?;
                    word.phones = phones;
                    word.word = Some(raw);
                    word.lang = Some("en".into());
                    word.how = Some(how.into());
                }
                Piece::Forced(syllables) => {
                    let replace = !input.no_lm_subst && syllables.len() == b - a;
                    for (k, s) in syllables.iter().enumerate() {
                        let (phones, h) = self
                            .readings
                            .get(&key(s))
                            .or_else(|| readings.next())
                            .context("missing reading")?;
                        word.phones.extend(phones.iter().cloned());
                        if replace && let Some(c) = h {
                            lm[a + k] = *c;
                            substituted += 1;
                        }
                    }
                    word.forced = Some(true);
                    word.word = Some(text[a..b].iter().collect());
                }
            }
            words.push(word);
        }
        ensure!(
            !words.is_empty() && words.len() < MAX_FRAMES,
            "invalid spoken word count"
        );
        let lm_text: String = lm.iter().collect();
        let prompt = format!("{PREFIX}{lm_text}\n<|assistant_channel|>");
        ensure!(prompt.matches(&lm_text).count() == 1, "ambiguous V2 prompt");
        let enc = encoder.artifact.char_encoding(&prompt)?;
        ensure!(enc.len() <= MAX_FRAMES, "V2 prompt too long");
        let offsets = enc.get_offsets();
        let prefix_token = offsets
            .iter()
            .rposition(|&(a, b)| a < b && b <= PREFIX.len())
            .context("missing V2 prefix")?;
        for w in &mut words {
            w.token = covered(offsets, PREFIX.len() + w.span.1 - 1, false)?;
        }
        let frontend = Frontend {
            words,
            prefix_token,
            n_tokens: enc.len(),
            lm_text,
        };
        // Stable across Python and Rust, independent of struct field order.
        let mut canonical = serde_json::to_value(&frontend)?;
        canonical.sort_all_objects();
        let digest = crate::sha256(&serde_json::to_vec(&canonical)?);
        let mut report = json!({"sha256":digest,"words":frontend.words.len(),"english":latin,"forced":forced,
            "substituted":substituted,"segments":q.segments.len(),"cached":cached,"fallback":q.syllables.len(),"inline":rewrite});
        if let Some(counts) = answers.selection {
            report["selection"] = json!(counts.fields());
        }
        if let Some(stats) = answers.tokenizer {
            report["tokenizer"] = json!(stats);
        }
        for (text, words) in q.segments.into_iter().zip(answers.segments) {
            self.cache.insert(text, words);
        }
        Ok((frontend, enc, report))
    }

    /// Tâi-lô code needs the words before it can splice or retag them.
    pub fn frontend(
        &mut self,
        input: Input,
        encoder: &Encoder,
        english: &English,
        mandarin: impl FnOnce(&Mandarin) -> Result<Answers>,
    ) -> Result<Value> {
        let (frontend, _, report) = self.prepare(&input, false, encoder, english, mandarin)?;
        Ok(json!({"frontend":frontend,"switch":report}))
    }

    /// Ordinary chunks stay inside the worker, including the tokenization.
    pub fn bind(
        &mut self,
        data: Inline,
        encoder: &Encoder,
        english: &English,
        mandarin: impl FnOnce(&Mandarin) -> Result<Answers>,
    ) -> Result<(Request, Value)> {
        let (frontend, encoding, report) =
            self.prepare(&data.input, true, encoder, english, mandarin)?;
        Ok((
            Request {
                text: data.input.text,
                tag: String::new(),
                frontend,
                encoding: Some(encoding),
                spans: data.spans,
                pauses: data.pauses,
                tail: data.tail,
            },
            report,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(text: &str, overrides: Vec<Override>) -> Result<Vec<(Span, Piece)>> {
        pieces(&text.chars().collect::<Vec<_>>(), overrides)
    }

    #[test]
    fn apostrophes_and_unicode_spans() {
        assert_eq!(
            scan("漢𠀀'Don't'，OK! A2", vec![]).unwrap(),
            vec![
                ((0, 3), Piece::Gap),
                ((3, 9), Piece::English),
                ((10, 12), Piece::English),
                ((14, 15), Piece::English),
                ((15, 16), Piece::Gap),
            ]
        );
        assert!(scan("，。！？  ", vec![]).unwrap().is_empty());
        assert!(scan(&"a".repeat(129), vec![]).is_err());
    }

    #[test]
    fn whole_latin_match_is_suppressed() {
        let read = vec!["ni3".to_string()];
        assert_eq!(
            scan(
                "aBCd 我Go",
                vec![(5, 6, read.clone()), (1, 3, read.clone())]
            )
            .unwrap(),
            vec![
                ((0, 1), Piece::Gap),
                ((1, 3), Piece::Forced(read.clone())),
                ((3, 5), Piece::Gap),
                ((5, 6), Piece::Forced(read)),
                ((6, 8), Piece::English)
            ]
        );
    }

    #[test]
    fn reject_bad_overrides() {
        let v = vec!["wo3".into()];
        for overrides in [
            vec![(0, 0, v.clone())],
            vec![(0, 3, v.clone())],
            vec![(0, 1, vec![])],
            vec![(0, 1, vec![String::new()])],
            vec![(0, 1, vec!["wo6".into()])],
            vec![(0, 2, v.clone()), (1, 2, v)],
        ] {
            assert!(scan("文章", overrides).is_err());
        }
    }

    #[test]
    fn pronunciation_aliases() {
        assert_eq!(key("lv0"), "lü5");
        assert_eq!(key("lu:4"), "lü4");
        assert_eq!(key("ㄌㄩˋ"), "ㄌㄩˋ");
        assert_eq!(key("ma1"), "ma1");
    }

    #[test]
    fn check_relative_spans_and_phones() {
        let q = Mandarin {
            segments: vec!["𠀀好".into()],
            syllables: vec!["dei3".into()],
        };
        let mut a: Answers = serde_json::from_value(json!({
            "segments":[[[[1,2],"好",1,["x","aw˨˩˦"]]]],"syllables":[[["tʰ","ej˨˩˦"],null]]
        }))
        .unwrap();
        a.validate(&q).unwrap();
        for span in [(1, 3), (0, 0), (2, 1)] {
            a.segments[0][0].span = span;
            assert!(a.validate(&q).is_err());
        }
        a.segments[0][0].span = (0, 1);
        a.segments[0][0].phones = vec!["en_AA".into()];
        assert!(a.validate(&q).is_err());
        a.segments[0].clear();
        a.syllables.clear();
        assert!(a.validate(&q).is_err());
        a.segments.clear();
        assert!(a.validate(&q).is_err());
    }

    #[test]
    fn bounded_relative_cache() {
        let mut cache = Segments::default();
        for i in 0..129 {
            cache.insert(i.to_string(), vec![]);
        }
        assert_eq!(cache.0.len(), 128);
        assert!(cache.lookup("0").is_none());
        assert!(cache.lookup("128").is_some());
        cache.insert("a".repeat(1025), vec![]);
        assert!(cache.lookup("1").is_some());
    }
}

#[cfg(test)]
mod local_tests {
    use super::*;

    #[test]
    fn clipped_spans_keep_scalar_offsets_and_round_ties_even() {
        let controls = markup::Controls {
            spans: vec![markup::Span {
                a: 0,
                b: 3,
                dur: Some(0.125),
                tl: Some("to-siā".into()),
                ..Default::default()
            }],
            pauses: vec![(3, 0.375)],
            anchors: vec![],
        };
        let chunk = split::Chunk {
            a: 1,
            b: 3,
            spans: vec![(0, 0, 2)],
            pauses: vec![(0, 2)],
        };
        let inline = Inline::from_chunk(&['𠮷', '多', '謝'], &controls, &chunk).unwrap();
        assert_eq!(inline.input.text, "多謝");
        assert_eq!(inline.spans[0].ticks, Some(12));
        assert_eq!(inline.readings, vec![(0, 2, "to-siā".to_owned())]);
        assert_eq!(inline.pauses, vec![(2, 38)]);
    }
}
