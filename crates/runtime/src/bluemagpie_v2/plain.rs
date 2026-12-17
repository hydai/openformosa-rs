//! V2 phone frontend, between the number reader and English compound splitting.
//! Keep the three ordered substitutions in renderer-v5/control.py: one pass
//! can change the input to the next, including across adjacent numbers.
use super::{markup::Normalized, split::MAX_BYTES};
use anyhow::{Result, ensure};
use serde::Deserialize;

// The release accepts Unicode decimal digits in times and rates, but only
// ASCII 0..5 in pinyin. Each Unicode 15.0 decimal block has ten consecutive
// digits. Starts match Python 3.12 unicodedata.decimal(chr(i), None) == 0.
pub(super) fn digit(c: char) -> Option<char> {
    if c.is_ascii() {
        return c.is_ascii_digit().then_some(c);
    }
    const ZEROS: &[u32] = &[
        0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
        0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
        0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0,
        0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0,
        0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60,
        0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0,
        0x1e950, 0x1fbf0,
    ];
    let n = c as u32;
    let i = ZEROS.partition_point(|z| *z <= n).checked_sub(1)?;
    char::from_digit(n - ZEROS[i], 10)
}

pub(super) fn whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

#[derive(Clone, Copy)]
enum Pattern {
    DecimalPercent,
    IntegerPercent,
    Decimal,
}

pub(super) fn digits_end(text: &[char], mut i: usize) -> usize {
    while i < text.len() && digit(text[i]).is_some() {
        i += 1;
    }
    i
}

fn substitute(text: &str, pattern: Pattern) -> String {
    const HAN: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
    let decimal = !matches!(pattern, Pattern::IntegerPercent);
    let percent = !matches!(pattern, Pattern::Decimal);
    let chars: Vec<_> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let end = digits_end(&chars, i);
        if end == i {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        let whole = &chars[i..end];
        i = end;
        let mut next = end;
        if decimal {
            if chars.get(end) != Some(&'.') || chars.get(end + 1).copied().and_then(digit).is_none()
            {
                out.extend(whole);
                continue;
            }
            next = digits_end(&chars, end + 1);
        }
        let fraction_end = next;
        if percent {
            while next < chars.len() && whitespace(chars[next]) {
                next += 1;
            }
            if !matches!(chars.get(next), Some('%' | '％')) {
                // Retry at the dot, not after the fraction. In 1.23.45%
                // the match starts at 23 even though 1.23 is a decimal.
                out.extend(whole);
                continue;
            }
            next += 1;
            out.push_str("百分之");
        }
        out.extend(whole);
        if decimal {
            out.push('點');
            for &c in &chars[end + 1..fraction_end] {
                let d = digit(c).expect("fraction already validated");
                out.push(HAN[d as usize - '0' as usize]);
            }
        }
        i = next;
    }
    out
}

/// Normalize one plain run. Never merge adjacent runs across control boundaries.
pub fn normalize(text: &str, latin: bool) -> Result<String> {
    ensure!(text.len() <= MAX_BYTES, "limit");
    let mut result = if text.contains(['%', '％']) {
        let percentages = if text.contains('.') {
            substitute(text, Pattern::DecimalPercent)
        } else {
            text.to_owned()
        };
        substitute(&percentages, Pattern::IntegerPercent)
    } else {
        text.to_owned()
    };
    if result.contains('.') {
        result = substitute(&result, Pattern::Decimal);
    }
    ensure!(
        latin || !result.bytes().any(|b| b.is_ascii_alphabetic()),
        "latin"
    );
    if result.contains('\n') {
        result = result.replace('\n', "。");
    }
    ensure!(result.len() <= MAX_BYTES, "limit");
    Ok(result)
}

/// ASCII runs matched by [A-Za-z][A-Za-z']{5,}, as byte offsets and slices.
pub(super) fn candidates(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut cursor = 0;
    std::iter::from_fn(move || {
        loop {
            let start = cursor + text[cursor..].find(|c: char| c.is_ascii_alphabetic())?;
            let length = text[start..]
                .bytes()
                .take_while(|&b| b.is_ascii_alphabetic() || b == b'\'')
                .count();
            cursor = start + length;
            if length >= 6 {
                return Some((start, &text[start..cursor]));
            }
        }
    })
}

fn candidate(text: &str) -> bool {
    candidates(text).next().is_some()
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plain {
    pub parts: Vec<String>,
    pub max_chars: usize,
    pub latin: bool,
    pub split_words: bool,
}

impl Plain {
    /// Return runs for immediate resolution, or request a host compound rewrite.
    pub fn normalize(self, expected: usize) -> Result<(Normalized, bool)> {
        ensure!(self.parts.len() == expected && self.max_chars > 0, "parts");
        let mut remaining = MAX_BYTES;
        let mut parts = Vec::with_capacity(expected);
        let mut rewrite = false;
        for raw in self.parts {
            let text = normalize(&raw, self.latin)?;
            ensure!(text.len() <= remaining, "limit");
            remaining -= text.len();
            rewrite |= self.split_words && candidate(&text);
            parts.push(text);
        }
        Ok((
            Normalized {
                parts,
                max_chars: self.max_chars,
            },
            rewrite,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn pinned_plain_runs() -> Result<()> {
        let probes: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/bluemagpie/plain/probes.json"
        ))?;
        assert_eq!(probes.len(), 48);
        for p in probes {
            match normalize(p["text"].as_str().unwrap(), p["latin"].as_bool().unwrap()) {
                Ok(out) => {
                    assert_eq!(out, p["after"], "{}", p["name"]);
                    assert_eq!(
                        candidate(&out),
                        p["rewrite"].as_bool().unwrap(),
                        "{}",
                        p["name"]
                    );
                }
                Err(e) => assert_eq!(e.to_string(), p["error"], "{}", p["name"]),
            }
        }
        println!("48 pinned plain probes OK");
        Ok(())
    }

    fn request(parts: &[&str], split_words: bool) -> Plain {
        Plain {
            parts: parts.iter().map(|t| t.to_string()).collect(),
            latin: true,
            max_chars: 7,
            split_words,
        }
    }

    #[test]
    fn preserve_boundaries_and_compound_policy() -> Result<()> {
        let (runs, rewrite) = request(&["3.", "5%", "pre", "train", ""], true).normalize(5)?;
        assert!(!rewrite);
        assert_eq!(runs.parts, ["3.", "百分之5", "pre", "train", ""]);
        assert_eq!(runs.max_chars, 7);
        for enabled in [true, false] {
            assert_eq!(
                request(&["3%", "pretrain"], enabled).normalize(2)?.1,
                enabled
            );
        }
        assert_eq!(normalize("5.7 \n％\r\n中文", false)?, "百分之5點七\r。中文");
        Ok(())
    }

    #[test]
    fn bounded_runs_and_expansion() -> Result<()> {
        assert!(request(&["甲"], false).normalize(2).is_err());
        assert!(normalize(&"9".repeat(MAX_BYTES + 1), true).is_err());
        assert!(normalize(&"1%".repeat(MAX_BYTES / 2), true).is_err());
        let large = "0".repeat(MAX_BYTES);
        assert_eq!(normalize(&large, false)?, large);
        assert!(request(&[&large, "0"], false).normalize(2).is_err());
        Ok(())
    }
}
