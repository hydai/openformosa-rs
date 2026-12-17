//! The MFA integer lattice runs after number normalization and mixed-text
//! splitting. Only ordinary substrings and the G2P spellings cross the pipe.
use super::super::{Mandarin, Pronunciations};
use super::{Alias, Answers, Batch, Candidates, Kind, MAX_FRAMES, Reading, Selector, Span};
use super::{NativePku, PkuRules};
use crate::bluemagpie_v2::plain::digit;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const HAN: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

// Work from left to right in groups of four. An empty group or a short
// following group contributes exactly one joining zero.
fn cardinal(digits: &[u8]) -> String {
    let mut out = String::new();
    let mut gap = false;
    for (place, group) in digits.rchunks(4).enumerate().rev() {
        let Some(first) = group.iter().position(|&d| d != 0) else {
            gap = !out.is_empty();
            continue;
        };
        if !out.is_empty() && (gap || first > 0) {
            out.push('零');
        }
        gap = false;
        let mut zero = false;
        for (i, &d) in group.iter().enumerate().skip(first) {
            if d == 0 {
                zero = true;
                continue;
            }
            if zero {
                out.push('零');
                zero = false;
            }
            let unit = group.len() - i - 1;
            if !(out.is_empty() && d == 1 && unit == 1) {
                out.push(HAN[d as usize]);
            }
            out.push_str(["", "十", "百", "千"][unit]);
        }
        out.push_str(["", "萬", "億"][place]);
    }
    if out.is_empty() {
        out.push('零');
    }
    out
}

fn spellings(digits: &[u8]) -> Vec<(Kind, String)> {
    let sequence = digits.iter().map(|&d| HAN[d as usize]).collect();
    let mut variants = vec![(Kind::DigitSequence, sequence)];
    // Single-digit cardinals duplicate the first spelling. Multi-digit
    // sequences beginning with zero never have a cardinal in this release.
    if digits.len() > 1 && digits[0] != 0 {
        let value = cardinal(digits);
        let mut chars = value.chars().peekable();
        let mut alternative = String::new();
        while let Some(c) = chars.next() {
            alternative.push(
                if c == '二' && matches!(chars.peek(), Some('百' | '千' | '萬' | '億')) {
                    '兩'
                } else {
                    c
                },
            );
        }
        let liang = value != alternative;
        variants.push((Kind::IntegerCardinal, value));
        if liang {
            variants.push((Kind::IntegerCardinalLiangVariant, alternative));
        }
    }
    variants
}

enum Piece {
    Ordinary(Span),
    Number(Span, Vec<Kind>),
}

/// A pending request owns the source spans and kinds. The host supplies
/// just the ordinary aliases and one ordered list of phones per spelling.
#[derive(Serialize)]
pub struct IntegerPlan<'a> {
    segments: Vec<&'a str>,
    syllables: &'a [String],
    #[serde(skip_serializing_if = "Vec::is_empty")]
    integers: Vec<String>,
    #[serde(skip)]
    layout: Vec<Vec<Piece>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply<T = Alias> {
    segments: Vec<Vec<T>>,
    syllables: Vec<Reading>,
    #[serde(default)]
    integers: Vec<Vec<String>>,
}

impl<'a> IntegerPlan<'a> {
    pub fn new(q: &'a Mandarin) -> Result<Self> {
        let mut plan = Self {
            segments: Vec::new(),
            syllables: &q.syllables,
            integers: Vec::new(),
            layout: Vec::with_capacity(q.segments.len()),
        };
        let mut numbers = 0;
        for text in &q.segments {
            let mut pieces = Vec::new();
            let mut chars = text.char_indices().peekable();
            let (mut byte, mut offset, mut pos) = (0, 0, 0);
            while let Some((i, c)) = chars.next() {
                let Some(d) = digit(c) else {
                    pos += 1;
                    continue;
                };
                if byte < i {
                    plan.segments.push(&text[byte..i]);
                    pieces.push(Piece::Ordinary((offset, pos)));
                }
                numbers += 1;
                ensure!(numbers < MAX_FRAMES, "too many Mandarin integers");
                let start = pos;
                let mut digits = vec![d as u8 - b'0'];
                while let Some(next) = chars.peek().and_then(|&(_, c)| digit(c)) {
                    ensure!(digits.len() < 12, "integer_outside_declared_12digit_scope");
                    chars.next();
                    digits.push(next as u8 - b'0');
                }
                let mut kinds = Vec::new();
                for (kind, spelling) in spellings(&digits) {
                    kinds.push(kind);
                    plan.integers.push(spelling);
                }
                pos += digits.len();
                pieces.push(Piece::Number((start, pos), kinds));
                byte = chars.peek().map_or(text.len(), |&(i, _)| i);
                offset = pos;
            }
            if byte < text.len() {
                plan.segments.push(&text[byte..]);
                pieces.push(Piece::Ordinary((offset, pos)));
            }
            plan.layout.push(pieces);
        }
        Ok(plan)
    }

    fn assemble(self, reply: Reply) -> Result<Batch> {
        ensure!(
            self.segments.len() == reply.segments.len()
                && self.integers.len() == reply.integers.len()
                && self.syllables.len() == reply.syllables.len(),
            "wrong Mandarin integer reply count"
        );
        let mut ordinary = reply.segments.into_iter();
        let mut generated = reply.integers.into_iter();
        let mut segments = Vec::with_capacity(self.layout.len());
        for pieces in self.layout {
            let mut words = Vec::new();
            for piece in pieces {
                match piece {
                    Piece::Ordinary((start, end)) => {
                        let mut cursor = 0;
                        for Alias((a, b), word, candidates) in
                            ordinary.next().context("missing ordinary segment")?
                        {
                            ensure!(
                                word.is_some() && cursor <= a && a < b && b <= end - start,
                                "invalid ordinary span or kind"
                            );
                            words.push(Alias((start + a, start + b), word, candidates));
                            cursor = b;
                        }
                    }
                    Piece::Number(span, kinds) => {
                        let mut candidates = Vec::new();
                        for kind in kinds {
                            let phones = generated.next().context("missing integer phones")?;
                            // The pinned Phonetisaurus rewriter returns up to two pronunciations.
                            ensure!((1..=2).contains(&phones.len()), "wrong integer G2P count");
                            candidates.extend(phones.into_iter().map(|p| (kind, p)));
                        }
                        words.push(Alias(span, None, Candidates::Integer(candidates)));
                    }
                }
            }
            segments.push(words);
        }
        Ok(Batch {
            segments,
            syllables: reply.syllables,
        })
    }

    pub fn resolve(self, selector: &Selector, bytes: &[u8]) -> Result<Answers> {
        selector.resolve_batch(self.assemble(serde_json::from_slice(bytes)?)?)
    }

    pub fn resolve_pku(
        self,
        selector: &Selector,
        rules: &PkuRules,
        mut ask: impl FnMut(Value) -> Result<Vec<u8>>,
    ) -> Result<Answers> {
        let inputs: Vec<_> = self
            .segments
            .iter()
            .map(|s| PkuRules::prepare(s, selector))
            .collect();
        let mut question = json!({"segments":inputs.iter().map(|i| &i.text).collect::<Vec<_>>(), "syllables":self.syllables});
        if !self.integers.is_empty() {
            question["integers"] = json!(self.integers);
        }
        let reply: Reply<u32> = serde_json::from_slice(&ask(question)?)?;
        ensure!(
            reply.segments.len() == inputs.len(),
            "wrong PKU segment count"
        );
        let mut segments: Vec<_> = self
            .segments
            .iter()
            .zip(&inputs)
            .zip(reply.segments)
            .map(|((source, input), codes)| rules.align(selector, source, input, codes))
            .collect::<Result<_>>()?;
        PkuRules::complete(&mut segments, ask)?;
        selector.resolve_batch(self.assemble(Reply {
            segments,
            syllables: reply.syllables,
            integers: reply.integers,
        })?)
    }

    /// Keep segmentation local. Only request pronunciations the worker lacks.
    pub fn resolve_tokenizer(
        self,
        selector: &Selector,
        model: &NativePku,
        ask: impl FnOnce(Value) -> Result<Vec<u8>>,
    ) -> Result<Answers> {
        self.resolve_local(selector, model, |syllables, integers, oov| {
            Ok(serde_json::from_slice(&ask(
                json!({"oov":oov, "syllables":syllables, "integers":integers}),
            )?)?)
        })
    }

    pub(crate) fn resolve_local(
        self,
        selector: &Selector,
        model: &NativePku,
        read: impl FnOnce(&[String], &[String], &[&str]) -> Result<Pronunciations>,
    ) -> Result<Answers> {
        let mut stats = [0; 3];
        let mut segments = Vec::with_capacity(self.segments.len());
        for source in &self.segments {
            let input = PkuRules::prepare(source, selector);
            let codes = model.codes(&input, &mut stats)?;
            segments.push(model.rules.align(selector, source, &input, codes)?);
        }
        let mut oov = vec![];
        let mut targets = vec![];
        for Alias(_, word, options) in segments.iter_mut().flatten() {
            if let Candidates::Generated(dst) = options {
                oov.push(word.as_deref().context("missing PKU word")?);
                targets.push(dst);
            }
        }
        let reply = if oov.is_empty() && self.syllables.is_empty() && self.integers.is_empty() {
            Pronunciations::default()
        } else {
            read(self.syllables, &self.integers, &oov)?
        };
        ensure!(
            reply.oov.len() == targets.len(),
            "wrong PKU G2P reply count"
        );
        for (dst, variants) in targets.into_iter().zip(reply.oov) {
            ensure!(
                (1..=2).contains(&variants.len()),
                "wrong PKU G2P variant count"
            );
            *dst = variants;
        }
        let mut answers = selector.resolve_batch(self.assemble(Reply {
            segments,
            syllables: reply.syllables,
            integers: reply.integers,
        })?)?;
        answers.tokenizer = Some(stats);
        Ok(answers)
    }

    pub fn resolve_spans(self, selector: &Selector, bytes: &[u8]) -> Result<Answers> {
        let reply: Reply<super::spans::Token> = serde_json::from_slice(bytes)?;
        ensure!(
            reply.segments.len() == self.segments.len(),
            "wrong token segment count"
        );
        let segments = self
            .segments
            .iter()
            .zip(reply.segments)
            .map(|(source, tokens)| selector.align(source, tokens))
            .collect::<Result<_>>()?;
        selector.resolve_batch(self.assemble(Reply {
            segments,
            syllables: reply.syllables,
            integers: reply.integers,
        })?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::io::{BufRead, BufReader};

    fn question(text: &[&str]) -> Mandarin {
        Mandarin {
            segments: text.iter().map(|s| s.to_string()).collect(),
            syllables: vec![],
        }
    }

    fn readings(text: &str) -> Result<Value> {
        let q = question(&[text]);
        let plan = IntegerPlan::new(&q)?;
        let mut spellings = plan.integers.into_iter();
        let mut rows = Vec::new();
        for piece in plan.layout.into_iter().flatten() {
            if let Piece::Number((a, b), kinds) = piece {
                let list: Vec<_> = kinds
                    .into_iter()
                    .map(|kind| (kind, spellings.next().unwrap()))
                    .collect();
                rows.push(json!([a, b, list]));
            }
        }
        assert!(spellings.next().is_none());
        Ok(Value::Array(rows))
    }

    #[test]
    fn gaps_and_liang() {
        for (number, expected) in [
            ("0", "零"),
            ("10", "十"),
            ("19", "十九"),
            ("1010", "一千零一十"),
            ("10001", "一萬零一"),
            ("100010", "十萬零一十"),
            ("100000010", "一億零一十"),
            ("100001000", "一億零一千"),
            ("100110010001", "一千零一億一千零一萬零一"),
            (
                "999999999999",
                "九千九百九十九億九千九百九十九萬九千九百九十九",
            ),
        ] {
            assert_eq!(
                cardinal(&number.bytes().map(|b| b - b'0').collect::<Vec<_>>()),
                expected
            );
        }
        assert_eq!(
            readings("200022222").unwrap(),
            json!([[
                0,
                9,
                [
                    ["digit_sequence", "二零零零二二二二二"],
                    ["integer_cardinal", "二億零二萬二千二百二十二"],
                    ["integer_cardinal_liang_variant", "兩億零兩萬兩千兩百二十二"]
                ]
            ]])
        );
    }

    #[test]
    fn unicode_offsets_and_bounds() {
        assert_eq!(
            readings("𠮷𝟎７和²٢號0").unwrap(),
            json!([
                [1, 3, [["digit_sequence", "零七"]]],
                [5, 6, [["digit_sequence", "二"]]],
                [7, 8, [["digit_sequence", "零"]]]
            ])
        );
        assert!(readings("１２３４５６７８９０１２").is_ok());
        assert!(readings("前000000000000０後").is_err());
        assert!(readings(&"1。".repeat(MAX_FRAMES)).is_err());
    }

    #[test]
    fn reassemble_spans_kinds_and_phone_order() -> Result<()> {
        let q = question(&["𠮷12家", "０", "文字"]);
        let plan = IntegerPlan::new(&q)?;
        assert_eq!(
            json!(plan),
            json!({"segments":["𠮷","家","文字"],"syllables":[],
            "integers":["一二","十二","零"]})
        );
        let batch = plan.assemble(serde_json::from_value(json!({
            "segments":[[[[0,1],"𠮷",["a"]]],[[[0,1],"家",1]],[[[0,2],"文字",1]]],
            "syllables":[], "integers":[["a","b"],["c","d"],["e"]]
        }))?)?;
        let first = &batch.segments[0];
        assert_eq!(first[0].0, (0, 1));
        assert_eq!(first[1].0, (1, 3));
        assert_eq!(first[2].0, (3, 4));
        assert_eq!(batch.segments[1][0].0, (0, 1));
        assert_eq!(batch.segments[2][0].0, (0, 2));
        let Candidates::Integer(list) = &first[1].2 else {
            panic!("missing integer")
        };
        assert_eq!(
            json!(list),
            json!([
                ["digit_sequence", "a"],
                ["digit_sequence", "b"],
                ["integer_cardinal", "c"],
                ["integer_cardinal", "d"]
            ])
        );
        Ok(())
    }

    #[test]
    fn invalid_group_or_span_cannot_cross_a_number() {
        let q = question(&["甲1"]);
        for reply in [
            json!({"segments":[[]],"syllables":[]}),
            json!({"segments":[[]],"syllables":[],"integers":[[]]}),
            json!({"segments":[[]],"syllables":[],"integers":[["a","b","c"]]}),
            json!({"segments":[[]],"syllables":[],"integers":[["a"],["b"]]}),
            json!({"segments":[[[[0,2],"甲",1]]],"syllables":[],"integers":[["a"]]}),
            json!({"segments":[[[[0,1],null,[["digit_sequence","a"]]]]],"syllables":[],"integers":[["a"]]}),
        ] {
            assert!(
                IntegerPlan::new(&q)
                    .unwrap()
                    .assemble(serde_json::from_value(reply).unwrap())
                    .is_err()
            );
        }
        let q = question(&["我"]);
        assert_eq!(json!(IntegerPlan::new(&q).unwrap()), json!(q));
    }

    #[test]
    #[ignore = "requires check_magpie_integers.py captures from the pinned MFA frontend"]
    fn release_lattices() -> Result<()> {
        let dir = std::env::var_os("OPENFORMOSA_INTEGER_PROBES")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../.local/magpie-integers")
            });
        let rows = BufReader::new(std::fs::File::open(dir.join("lattices.jsonl"))?);
        let mut total = 0;
        let mut rejected = 0;
        for row in rows.lines() {
            let (text, expected): (String, Value) = serde_json::from_str(&row?)?;
            let actual = match readings(&text) {
                Ok(value) => value,
                Err(e) => {
                    assert_eq!(e.to_string(), "integer_outside_declared_12digit_scope");
                    rejected += 1;
                    Value::Null
                }
            };
            total += 1;
            assert_eq!(actual, expected, "integer row {total}");
        }
        eprintln!("release integer lattices={total} rejected={rejected}");
        assert_eq!((total, rejected), (18_904, 606));
        Ok(())
    }
}
