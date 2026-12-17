//! Inline controls for the pinned V2 phone frontend (renderer-v5/control.py).
//! Scan before language processing, then resolve positions after each plain
//! run has gone through number reading, plain normalization and rewriting.
use super::{
    acoustic::MAX_FRAMES,
    plain::{digit, whitespace},
    split::{self, Attribute, MAX_BYTES, MAX_MARKS},
};
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

#[derive(Default, Debug)]
pub struct Markup {
    // Unicode scalar ranges in the original input, not UTF-8 byte positions.
    runs: Vec<(usize, usize)>,
    // During the scan every position is a boundary between runs.
    controls: Controls,
}

#[derive(Debug, Default, Serialize)]
pub struct Controls {
    pub spans: Vec<Span>,
    pub pauses: Vec<(usize, f64)>,
    pub anchors: Vec<(usize, f64, Option<f64>)>,
}

#[derive(Debug, Default, Serialize)]
pub struct Span {
    pub a: usize,
    pub b: usize,
    pub dur: Option<f64>,
    pub rate: Option<f64>,
    pub emph: u8,
    pub pron: Option<Vec<String>>,
    pub say: Option<String>,
    pub tl: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Normalized {
    pub parts: Vec<String>,
    pub max_chars: usize,
}

fn decimal(token: &str) -> Option<f64> {
    let mut dot = false;
    let mut value = String::new();
    for c in token.chars() {
        if c == '.' && !dot && !value.is_empty() {
            dot = true;
            value.push('.');
        } else {
            value.push(digit(c)?);
        }
    }
    if value.ends_with('.') {
        return None;
    }
    value.parse().ok()
}

pub(super) fn pronunciation(token: &str) -> bool {
    const ZHUYIN: &str =
        "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦˊˇˋ˙";
    token
        .strip_suffix(|c| matches!(c, '0'..='5'))
        .is_some_and(|s| {
            !s.is_empty()
                && s.chars()
                    .all(|c| c.is_ascii_lowercase() || matches!(c, 'ü' | ':'))
        })
        || token.chars().all(|c| ZHUYIN.contains(c))
}

impl Span {
    fn parse(a: usize, b: usize, body: &str) -> Result<Self> {
        let mut span = Self {
            a,
            b,
            ..Self::default()
        };
        let mut reading: Option<Vec<&str>> = None;
        let separator = |c: char| whitespace(c) || matches!(c, ',' | '，');
        for token in body.split(separator).filter(|s| !s.is_empty()) {
            if let Some(("台羅" | "台" | "臺羅" | "臺" | "tl", rest)) =
                token.split_once([':', '：'])
            {
                reading = Some(if rest.is_empty() { vec![] } else { vec![rest] });
            } else if let Some(s) = token.strip_prefix('=').filter(|s| !s.is_empty()) {
                span.say = Some(s.into());
            } else if let Some(d) = token.strip_suffix('s').and_then(decimal) {
                span.dur = Some(d);
            } else if let Some(r) = token.strip_prefix('x').and_then(decimal) {
                span.rate = Some(r);
            } else if matches!(token, "重" | "!" | "！" | "emph") {
                span.emph = 1;
            } else if matches!(token, "重重" | "!!" | "！！" | "emph2") {
                span.emph = 2;
            } else if let Some(parts) = &mut reading {
                parts.push(token);
            } else if pronunciation(token) {
                span.pron.get_or_insert_default().push(token.into());
            } else {
                bail!("attribute");
            }
        }
        if let Some(parts) = reading {
            ensure!(!parts.is_empty(), "tailo");
            span.tl = Some(parts.join(" "));
        }
        ensure!(
            span.dur.is_none_or(|d| d.is_finite() && d > 0.)
                && span.rate.is_none_or(|r| (0.3..=3.).contains(&r)),
            "range"
        );
        Ok(span)
    }

    fn split_span(&self) -> split::Span {
        let attrs = [
            (self.dur.is_some(), Attribute::Dur),
            (self.rate.is_some(), Attribute::Rate),
            (self.emph != 0, Attribute::Emph),
            (self.pron.is_some(), Attribute::Pron),
            (self.say.is_some(), Attribute::Say),
            (self.tl.is_some(), Attribute::Tl),
        ]
        .into_iter()
        .filter_map(|(active, k)| active.then_some(k))
        .collect();
        split::Span {
            a: self.a,
            b: self.b,
            attrs,
        }
    }
}

impl Controls {
    fn standalone(&mut self, pos: usize, body: &str) -> Result<()> {
        let Some(value) = body.strip_suffix('s') else {
            bail!("standalone")
        };
        let time = |s: &str| {
            decimal(s)
                .filter(|v| v.is_finite())
                .ok_or_else(|| anyhow::anyhow!("standalone"))
        };
        if let Some(cue) = value.strip_prefix('@') {
            ensure!(self.anchors.len() < MAX_FRAMES, "limit");
            let (start, end) = if let Some((a, b)) = cue.split_once('-') {
                (time(a)?, Some(time(b)?))
            } else {
                (time(cue)?, None)
            };
            self.anchors.push((pos, start, end));
        } else {
            ensure!(self.pauses.len() < MAX_MARKS, "limit");
            self.pauses.push((pos, time(value)?));
        }
        Ok(())
    }
}

impl Markup {
    pub fn scan(raw: &str) -> Result<Self> {
        ensure!(raw.len() <= MAX_BYTES, "limit");
        let text: Vec<_> = raw.chars().collect();
        let mut plan = Self::default();
        let mut stack = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let c = text[i];
            if !matches!(c, '[' | ']' | '{') {
                let start = i;
                while i < text.len() && !matches!(text[i], '[' | ']' | '{') {
                    i += 1;
                }
                plan.runs.push((start, i));
                continue;
            }
            let pos = plan.runs.len();
            i += 1;
            if c == '[' {
                ensure!(plan.controls.spans.len() + stack.len() < MAX_MARKS, "limit");
                stack.push(pos);
                continue;
            }
            if c == ']' {
                ensure!(text.get(i) == Some(&'{') && !stack.is_empty(), "closing");
                i += 1;
            }
            let start = i;
            while i < text.len() && !matches!(text[i], '{' | '}') {
                i += 1;
            }
            if text.get(i) != Some(&'}') {
                bail!(if c == ']' { "closing" } else { "standalone" });
            }
            let body: String = text[start..i].iter().collect();
            i += 1;
            if c == ']' {
                let a = stack.pop().ok_or_else(|| anyhow::anyhow!("closing"))?;
                ensure!(a < pos, "empty");
                plan.controls.spans.push(Span::parse(a, pos, &body)?);
            } else {
                plan.controls.standalone(pos, &body)?;
            }
        }
        ensure!(stack.is_empty(), "opening");
        let mut prev = None;
        for &(_, start, end) in &plan.controls.anchors {
            ensure!(
                prev.is_none_or(|p| p < start) && end.is_none_or(|t| t > start),
                "cues"
            );
            prev = Some(start);
        }
        Ok(plan)
    }

    pub fn runs(&self) -> &[(usize, usize)] {
        &self.runs
    }

    /// Resolve a single scan exactly once. The input parts must be in scan order.
    pub fn resolve(self, input: Normalized) -> Result<(Controls, split::Request)> {
        ensure!(
            input.parts.len() == self.runs.len() && input.max_chars > 0,
            "parts"
        );
        let mut offsets = vec![0];
        let mut text = String::new();
        let mut length = 0;
        for part in input.parts {
            ensure!(part.len() <= MAX_BYTES - text.len(), "limit");
            length += part.chars().count();
            offsets.push(length);
            text.push_str(&part);
        }
        let mut controls = self.controls;
        let mut pron_end = 0;
        for s in &mut controls.spans {
            s.a = offsets[s.a];
            s.b = offsets[s.b];
            ensure!(s.a < s.b, "empty");
            // Spans are in closing order: any overlap with a previous
            // pronunciation is a nested annotation, never a crossing one.
            if s.pron.is_some() {
                ensure!(pron_end <= s.a, "overlap");
                pron_end = s.b;
            }
        }
        for (p, _) in &mut controls.pauses {
            *p = offsets[*p];
        }
        for (p, _, _) in &mut controls.anchors {
            *p = offsets[*p];
        }
        let request = split::Request {
            text,
            max_chars: input.max_chars,
            cues: controls.anchors.iter().map(|a| a.0).collect(),
            pauses: controls.pauses.iter().map(|p| p.0).collect(),
            spans: controls.spans.iter().map(Span::split_span).collect(),
        };
        Ok((controls, request))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn pinned_parser_and_errors() -> Result<()> {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/bluemagpie-v2-markup.json"
        ))?;
        let expected: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/bluemagpie/markup/probes.json"
        ))?;
        let cases = fixture["probes"].as_array().unwrap();
        assert_eq!((cases.len(), expected.len()), (52, 52));
        for (case, gold) in cases.iter().zip(expected) {
            let raw = case["text"].as_str().unwrap();
            let chars: Vec<_> = raw.chars().collect();
            let name = &case["name"];
            assert_eq!(*name, gold["name"]);
            let result = Markup::scan(raw).and_then(|plan| {
                let runs: Vec<String> = plan
                    .runs()
                    .iter()
                    .map(|&(a, b)| chars[a..b].iter().collect())
                    .collect();
                let parts = if gold.get("error").is_some() {
                    runs
                } else {
                    assert_eq!(json!(runs), gold["plain"], "{name}");
                    serde_json::from_value(gold["normalized"].clone())?
                };
                plan.resolve(Normalized {
                    parts,
                    max_chars: 60,
                })
            });
            match result {
                Ok((controls, request)) => {
                    assert_eq!(json!(controls), gold["controls"], "{name}");
                    request.split()?;
                }
                Err(e) => assert_eq!(e.to_string(), gold["error"], "{name}"),
            }
        }
        println!("52 pinned markup probes OK");
        Ok(())
    }

    #[test]
    fn normalized_offsets_and_cuts() -> Result<()> {
        let plan = Markup::scan("[3%]{重}{0.2s}[銀行]{yin2 hang2}。")?;
        let (controls, req) = plan.resolve(Normalized {
            parts: vec!["百分之三".into(), "銀行".into(), "。".into()],
            max_chars: 5,
        })?;
        assert_eq!(controls.pauses, [(4, 0.2)]);
        let split = req.split()?;
        assert_eq!(split.protect, [(4, 6)]);
        assert_eq!(split.chunks[0].spans, [(0, 0, 4), (1, 4, 6)]);
        Ok(())
    }

    #[test]
    fn bounded_and_non_recursive() -> Result<()> {
        let raw = format!("{}甲{}", "[".repeat(MAX_MARKS), "]{}".repeat(MAX_MARKS));
        let scan = Markup::scan(&raw)?;
        assert_eq!(scan.runs().len(), 1);
        assert!(Markup::scan(&format!("[{raw}]{{}}")).is_err());
        assert!(Markup::scan(&"{0s}".repeat(MAX_MARKS + 1)).is_err());
        assert!(Markup::scan(&"a".repeat(MAX_BYTES + 1)).is_err());
        assert!(Markup::scan(&format!("{{{}s}}", "9".repeat(400))).is_err());
        assert!(Markup::scan(&format!("[字]{{{}s}}", "9".repeat(400))).is_err());
        let cues: String = (0..=MAX_FRAMES).map(|i| format!("{{@{i}s}}")).collect();
        assert!(Markup::scan(&cues).is_err());
        for parts in [vec![], vec![String::new()], vec!["a".repeat(MAX_BYTES + 1)]] {
            assert!(
                Markup::scan("[甲]{重}")?
                    .resolve(Normalized {
                        parts,
                        max_chars: 1
                    })
                    .is_err()
            );
        }
        Ok(())
    }
}
