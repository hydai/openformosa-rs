//! Format numbers before context inference (reading/num_reader.py).
//! Coordinates are Unicode scalar offsets. Classifier spans are sentence-local.
use super::{
    markup::Markup,
    plain::{digit, digits_end, whitespace},
    split::MAX_BYTES,
};
use anyhow::{Result, ensure};
use serde::Serialize;

pub(super) type Sentence = (usize, usize, Vec<(usize, usize)>);

#[derive(Debug, Serialize)]
pub struct Plan {
    pub(super) formatted: String,
    pub(super) sentences: Vec<Sentence>,
}

fn commas(text: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    for (i, &c) in text.iter().enumerate() {
        if c == ',' && i > 0 && digit(text[i - 1]).is_some() && digits_end(text, i + 1) == i + 4 {
            continue;
        }
        out.push(c);
    }
    out
}

fn space_end(text: &[char], mut i: usize) -> usize {
    while i < text.len() && whitespace(text[i]) {
        i += 1;
    }
    i
}

fn small(text: &[char]) -> usize {
    debug_assert!((1..=2).contains(&text.len()));
    text.iter().fold(0, |n, &c| {
        n * 10 + (digit(c).expect("decimal digit") as usize - '0' as usize)
    })
}

// Only clock minutes and fractions use cardinal(), so 0..59 is sufficient.
fn cardinal(n: usize, out: &mut Vec<char>) {
    const HAN: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
    debug_assert!(n <= 59);
    if n >= 20 {
        out.push(HAN[n / 10]);
    }
    if n >= 10 {
        out.push('十');
    }
    if n < 10 || !n.is_multiple_of(10) {
        out.push(HAN[n % 10]);
    }
}

#[derive(Clone, Copy)]
enum Rule {
    Clock,
    Slash,
    Range,
}

impl Rule {
    fn separator(self, c: char) -> bool {
        match self {
            Self::Clock => matches!(c, ':' | '：'),
            Self::Slash => matches!(c, '/' | '／'),
            Self::Range => matches!(c, '-' | '~' | '～'),
        }
    }

    // Inspect both runs against the original input to this pass. Even a clock
    // or date left unchanged consumes its match, including the slash suffix.
    fn pair(self, text: &[char], a: usize, b: usize, out: &mut Vec<char>) -> Option<usize> {
        let range = matches!(self, Self::Range);
        if (a > 0 && (text[a - 1] == '.' || (!range && self.separator(text[a - 1]))))
            || (!range && b - a > 2)
        {
            return None;
        }
        let sep = if range { space_end(text, b) } else { b };
        if !self.separator(*text.get(sep)?) {
            return None;
        }
        let c = if range {
            space_end(text, sep + 1)
        } else {
            sep + 1
        };
        let d = digits_end(text, c);
        if c == d || (!range && d - c > 2) {
            return None;
        }
        if range {
            if text.get(d) == Some(&'.') {
                return None;
            }
            out.extend(&text[a..b]);
            out.push('到');
            out.extend(&text[c..d]);
            return Some(d);
        }
        if text.get(d).is_some_and(|&ch| self.separator(ch)) {
            return None;
        }
        let x = small(&text[a..b]);
        let y = small(&text[c..d]);
        if matches!(self, Self::Clock) {
            if d - c != 2 {
                return None;
            }
            if x > 24 || y > 59 {
                out.extend(&text[a..d]);
            } else {
                out.extend(x.to_string().chars());
                out.push('點');
                match y {
                    0 => (),
                    30 => out.push('半'),
                    _ => {
                        if y < 10 {
                            out.push('零');
                        }
                        cardinal(y, out);
                        out.push('分');
                    }
                }
            }
            return Some(d);
        }

        let day = |i| matches!(text.get(i), Some('日' | '號'));
        let mut end = space_end(text, d);
        end += usize::from(day(end));
        // The pinned callback tests for a day suffix *after* the optional
        // suffix consumed by the regex. In particular, 1/3日 means 三分之一.
        if x < y && y <= 10 && !day(space_end(text, end)) {
            cardinal(y, out);
            out.extend(['分', '之']);
            cardinal(x, out);
        } else if (1..=12).contains(&x) && (1..=31).contains(&y) {
            out.extend(format!("{x}月{y}號").chars());
        } else {
            out.extend(&text[a..end]);
        }
        Some(end)
    }

    fn apply(self, text: &[char]) -> Vec<char> {
        let mut out = Vec::with_capacity(text.len());
        let mut i = 0;
        while i < text.len() {
            let end = digits_end(text, i);
            if i == end {
                out.push(text[i]);
                i += 1;
            } else if let Some(next) = self.pair(text, i, end, &mut out) {
                i = next;
            } else {
                out.extend(&text[i..end]);
                i = end;
            }
        }
        out
    }
}

fn candidates(text: &[char]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0;
    while i < text.len() {
        let end = digits_end(text, i);
        if end == i {
            i += 1;
            continue;
        }
        if end - i >= 2
            && text[i] != '0'
            && (i == 0 || text[i - 1] != '.')
            && text.get(end) != Some(&'.')
            && !matches!(text.get(space_end(text, end)), Some('%' | '％'))
        {
            spans.push((i, end));
        }
        i = end;
    }
    spans
}

fn sentences(text: &[char]) -> Vec<Sentence> {
    let stop = |c| matches!(c, '。' | '！' | '？' | '!' | '?' | '\n');
    let mut result = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if stop(text[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < text.len() && !stop(text[i]) {
            i += 1;
        }
        while i < text.len() && stop(text[i]) {
            i += 1;
        }
        result.push((start, i, candidates(&text[start..i])));
    }
    result
}

fn plan(text: &[char]) -> Option<Plan> {
    if !text.iter().any(|&c| digit(c).is_some()) {
        return None;
    }
    let mut chars = commas(text);
    for rule in [Rule::Clock, Rule::Slash, Rule::Range] {
        chars = rule.apply(&chars);
    }
    Some(Plan {
        formatted: chars.iter().collect(),
        sentences: sentences(&chars),
    })
}

/// Scan once for both markup and number processing. Do not join digits across
/// a markup boundary or allow a rewrite to exceed the plain-text byte budget.
pub fn prepare(raw: &str, markup: &Markup) -> Result<Vec<Option<Plan>>> {
    ensure!(raw.len() <= MAX_BYTES, "limit");
    let chars: Vec<_> = raw.chars().collect();
    let mut remaining = MAX_BYTES;
    let mut plans = Vec::with_capacity(markup.runs().len());
    for &(a, b) in markup.runs() {
        let run = chars.get(a..b).ok_or_else(|| anyhow::anyhow!("parts"))?;
        let p = plan(run);
        let bytes = p.as_ref().map_or_else(
            || run.iter().map(|c| c.len_utf8()).sum(),
            |p| p.formatted.len(),
        );
        ensure!(bytes <= remaining, "limit");
        remaining -= bytes;
        plans.push(p);
    }
    Ok(plans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn reference_rules() -> Result<()> {
        let probes: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/bluemagpie/rules/probes.json"
        ))?;
        assert_eq!(probes.len(), 64);
        for p in probes {
            let raw = p["text"].as_str().unwrap();
            assert_eq!(
                json!(plan(&raw.chars().collect::<Vec<_>>())),
                p["plan"],
                "{}",
                p["name"]
            );
        }
        println!("64 pinned rules probes OK");
        Ok(())
    }

    #[test]
    fn separate_runs_and_unicode_spans() -> Result<()> {
        let raw = "1[2]{重}點[３／５]{重}，𐒡𝟜人。";
        let parts = prepare(raw, &Markup::scan(raw)?)?;
        assert_eq!(parts.len(), 5);
        assert!(parts[2].is_none());
        assert_eq!(parts[0].as_ref().unwrap().sentences[0].2, []);
        assert_eq!(parts[3].as_ref().unwrap().formatted, "五分之三");
        assert_eq!(parts[4].as_ref().unwrap().sentences, [(0, 5, vec![(1, 3)])]);
        Ok(())
    }

    #[test]
    fn bounded_expansion_and_long_runs() -> Result<()> {
        let raw = "９".repeat(MAX_BYTES / 3);
        let p = prepare(&raw, &Markup::scan(&raw)?)?;
        assert_eq!(p[0].as_ref().unwrap().sentences[0].2, [(0, MAX_BYTES / 3)]);
        let large = "1/3 ".repeat(MAX_BYTES / 4);
        assert!(prepare(&large, &Markup::scan(&large)?).is_err());
        Ok(())
    }
}
