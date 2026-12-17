//! Tâi-lô phone frontend for the fixed V2 release. All spans count characters.
//! Tables contain vocabulary and phone rows only, never captured utterances.
use super::super::TAG;
use super::{
    Answers, CodeSwitch, Encoder, English, Frontend, Inline, Input, Mandarin, PREFIX, Request,
    Word, covered,
};
use crate::bluemagpie_v2::{acoustic::MAX_FRAMES, split::MAX_BYTES};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{borrow::Cow, collections::HashMap, fs, path::Path};
use unicode_normalization::UnicodeNormalization;

type Map = HashMap<String, String>;
type Override = (usize, usize, String);

#[derive(Deserialize)]
pub(crate) struct LanguageData {
    zh: Map,
    fixes: Map,
    tw_only: String,
    phones: HashMap<String, [Vec<String>; 2]>,
}

pub(crate) struct Taiwanese {
    data: LanguageData,
    translations: Map,
    readings: Map,
    links: Map,
}

fn han(c: char) -> bool {
    matches!(c,'㐀'..='鿿'|'\u{20000}'..='\u{3ffff}')
}

fn parse(text: &str) -> Result<Vec<(String, bool)>> {
    let chars: Vec<_> = text.nfd().collect();
    let letter =
        |c: char| c.is_ascii_alphabetic() || matches!(c,'À'..='ɏ'|'\u{300}'..='\u{36f}'|'ⁿ');
    let mut out: Vec<(String, bool)> = vec![];
    let mut i = 0;
    let mut last = None;
    while i < chars.len() {
        if !letter(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        let mut base = String::new();
        let mut tone = None;
        while i < chars.len() && letter(chars[i]) {
            let c = chars[i].to_ascii_lowercase();
            i += 1;
            match c {
                'a'..='z' => base.push(c),
                'ⁿ' => base.push_str("nn"),
                '\u{358}' => base.push('o'),
                _ if tone.is_none() => {
                    tone = match c {
                        '\u{301}' => Some('2'),
                        '\u{300}' => Some('3'),
                        '\u{302}' => Some('5'),
                        '\u{30c}' => Some('6'),
                        '\u{304}' => Some('7'),
                        '\u{30d}' => Some('8'),
                        '\u{30b}' => Some('9'),
                        _ => None,
                    }
                }
                _ => {}
            }
        }
        if let Some(&d @ '1'..='9') = chars.get(i) {
            tone = Some(d);
            i += 1;
        }
        if base.is_empty() {
            last = None;
            continue;
        }
        if let Some(end) = last
            && chars[end..start] == ['-']
        {
            out.last_mut().unwrap().1 = true;
        }
        base.push(tone.unwrap_or_else(|| {
            if base.ends_with(['p', 't', 'k', 'h']) {
                '4'
            } else {
                '1'
            }
        }));
        out.push((base, false));
        ensure!(out.len() < MAX_FRAMES, "too many Tâi-lô syllables");
        last = Some(i);
    }
    ensure!(!out.is_empty(), "empty Tâi-lô reading");
    Ok(out)
}

struct Group {
    a: usize,
    b: usize,
    syllables: Vec<String>,
    links: Vec<bool>,
}

impl Group {
    fn new(a: usize, b: usize, syllables: Vec<String>) -> Self {
        let mut links = vec![true; syllables.len()];
        if let Some(t) = links.last_mut() {
            *t = false;
        }
        Self {
            a,
            b,
            syllables,
            links,
        }
    }
}

impl Taiwanese {
    pub(crate) fn load(bundle: &Path, data: LanguageData) -> Result<Self> {
        let pin: Value = serde_json::from_str(include_str!(
            "../../../../../../references/bluemagpie-v2.json"
        ))?;
        let read = |name: &str| -> Result<Map> {
            let path = bundle.join(name);
            let entry = &pin["files"][name];
            ensure!(
                fs::metadata(&path)?.len() == entry["bytes"],
                "wrong length for {name}"
            );
            let raw = fs::read(path)?;
            ensure!(
                crate::sha256(&raw) == entry["sha256"],
                "wrong digest for {name}"
            );
            Ok(serde_json::from_slice(&raw)?)
        };
        Ok(Self {
            data,
            translations: read("tables/zh2tw.json")?,
            readings: read("tables/han2tl.json")?,
            links: read("tables/tl_words.json")?,
        })
    }

    pub(crate) fn normalize<'a>(&self, text: &'a str) -> (Cow<'a, str>, bool) {
        let Some(body) = text.trim_start().strip_prefix(TAG) else {
            return (Cow::Borrowed(text), false);
        };
        if body.contains('{') {
            return (Cow::Borrowed(body), true);
        }
        let translated = |s: &str| {
            (!s.contains(|c: char| self.data.tw_only.contains(c)))
                .then(|| self.translations.get(s.trim()))
                .flatten()
        };
        if let Some(t) = translated(body) {
            return (Cow::Owned(t.clone()), true);
        }
        let mut result = String::new();
        for part in body.split_inclusive(['。', '！', '？', '!', '?']) {
            result.push_str(translated(part).map_or(part, String::as_str));
        }
        (Cow::Owned(result), true)
    }

    // Word membership (up to six characters) controls internal sandhi,
    // independently of the four-character reading lookup below.
    fn links(&self, chars: &[char]) -> Vec<bool> {
        let mut links = vec![false; chars.len()];
        let mut i = 0;
        while i < chars.len() {
            if let Some((len, mask)) = (2..=6.min(chars.len() - i)).rev().find_map(|n| {
                self.links
                    .get(&chars[i..i + n].iter().collect::<String>())
                    .map(|s| (n, s))
            }) {
                for (dst, bit) in links[i..i + len].iter_mut().zip(mask.bytes()) {
                    *dst = bit == b'1';
                }
                i += len;
            } else {
                i += 1;
            }
        }
        links
    }

    fn marked(&self, chars: &[char], (a, b, tl): &Override, splice: bool) -> Result<Vec<Group>> {
        let entries = parse(tl)?;
        let indices: Vec<_> = (*a..*b)
            .filter(|&i| {
                if splice {
                    matches!(chars[i], '一'..='鿿')
                } else {
                    han(chars[i])
                }
            })
            .collect();
        let (syllables, mut links): (Vec<_>, Vec<_>) = entries.into_iter().unzip();
        if indices.len() != syllables.len() {
            let mut group = Group::new(*a, *b, syllables);
            if tl.contains('-') {
                group.links = links;
            }
            return Ok(vec![group]);
        }
        if !tl.contains('-') {
            links = self.links(&indices.iter().map(|&i| chars[i]).collect::<Vec<_>>());
        }
        Ok(syllables
            .into_iter()
            .enumerate()
            .map(|(i, syllable)| {
                let a = indices[i];
                Group {
                    a,
                    b: a + 1,
                    syllables: vec![syllable],
                    links: vec![links[i] && indices.get(i + 1) == Some(&(a + 1))],
                }
            })
            .collect())
    }

    fn groups(
        &self,
        chars: &[char],
        marked: &[Override],
        segments: Option<&Frontend>,
    ) -> Result<Vec<Group>> {
        let n = chars.len();
        let written = chars
            .iter()
            .any(|&c| "毋袂佇咧矣仔閣攏啥遮遐佮欲予阮恁逐蹛个濟媠".contains(c));
        let special = if written {
            &self.data.fixes
        } else {
            &self.data.zh
        };
        let mut cut = vec![false; n + 1];
        if !written && let Some(front) = segments {
            for w in &front.words {
                cut[w.span.0] = true;
                cut[w.span.1] = true;
            }
        }
        let mut blocked = vec![false; n];
        let mut groups = vec![];
        for span in marked {
            ensure!(
                !blocked[span.0..span.1].contains(&true),
                "overlapping Taiwanese readings"
            );
            blocked[span.0..span.1].fill(true);
            groups.extend(self.marked(chars, span, false)?);
        }
        let mut normal = vec![];
        let mut i = 0;
        while i < n {
            if blocked[i] || !han(chars[i]) {
                i += 1;
                continue;
            }
            let mut end = i + 1;
            while end < n && !cut[end] && !blocked[end] && han(chars[end]) {
                end += 1;
            }
            while i < end {
                let mut advance = 1;
                for len in (1..=4.min(end - i)).rev() {
                    let key: String = chars[i..i + len].iter().collect();
                    let alt = special.get(&key);
                    let Some(syl) = alt.or_else(|| self.readings.get(&key)) else {
                        continue;
                    };
                    // Do not cut through a longer dictionary word starting
                    // inside a non-dictionary reading.
                    if len > 1
                        && alt.is_none()
                        && !self.links.contains_key(&key)
                        && (i + 1..i + len).any(|j| {
                            (i + len + 1..=end.min(j + 4)).any(|k| {
                                self.links
                                    .contains_key(&chars[j..k].iter().collect::<String>())
                            })
                        })
                    {
                        continue;
                    }
                    let group = Group::new(
                        i,
                        i + len,
                        syl.split_whitespace().map(str::to_owned).collect(),
                    );
                    if alt.is_some() {
                        blocked[i..i + len].fill(true);
                        groups.push(group);
                    } else {
                        normal.push(group);
                    }
                    advance = len;
                    break;
                }
                i += advance;
            }
        }
        let mut joined = vec![false; n];
        i = 0;
        while i < n {
            if blocked[i] || !han(chars[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < n && !blocked[i] && han(chars[i]) {
                i += 1;
            }
            joined[start..i].copy_from_slice(&self.links(&chars[start..i]));
        }
        for mut group in normal {
            if group.syllables.len() == group.b - group.a {
                group.links.copy_from_slice(&joined[group.a..group.b]);
            }
            groups.push(group);
        }
        groups.sort_by_key(|g| g.a);
        for i in 0..groups.len() {
            if groups.get(i + 1).is_none_or(|next| next.a != groups[i].b)
                && let Some(link) = groups[i].links.last_mut()
            {
                *link = false;
            }
        }
        ensure!(!groups.is_empty(), "no Taiwanese reading for input");
        Ok(groups)
    }

    fn words(
        &self,
        groups: Vec<Group>,
        token: impl Fn(usize) -> Result<usize>,
    ) -> Result<Vec<Word>> {
        let mut words = vec![];
        for g in groups {
            let len = g.syllables.len();
            let aligned = g.b - g.a == len;
            let mut phones = Vec::new();
            for (i, (mut syl, link)) in g.syllables.into_iter().zip(g.links).enumerate() {
                if syl.ends_with('6') {
                    syl.pop();
                    syl.push('2');
                }
                if syl.ends_with('9') {
                    syl.pop();
                    syl.push('5');
                }
                let rows = self
                    .data
                    .phones
                    .get(&syl)
                    .context("unrecognized Tâi-lô syllable")?;
                phones.extend_from_slice(&rows[usize::from(link)]);
                if aligned || i + 1 == len {
                    let span = if aligned {
                        (g.a + i, g.a + i + 1)
                    } else {
                        (g.a, g.b)
                    };
                    words.push(Word {
                        span,
                        phones: std::mem::take(&mut phones),
                        lang: Some("nan".into()),
                        token: token(span.0)?,
                        ..Word::default()
                    });
                    ensure!(words.len() < MAX_FRAMES, "too many Taiwanese words");
                }
            }
        }
        Ok(words)
    }
}

impl CodeSwitch {
    pub(crate) fn bind_local(
        &mut self,
        mut data: Inline,
        encoder: &Encoder,
        english: &English,
        tw: &Taiwanese,
        tagged: bool,
        mut mandarin: impl FnMut(&Mandarin) -> Result<Answers>,
    ) -> Result<Request> {
        if !tagged && data.readings.is_empty() {
            return self.bind(data, encoder, english, mandarin).map(|r| r.0);
        }
        let chars: Vec<_> = data.input.text.chars().collect();
        ensure!(data.input.text.len() <= MAX_BYTES, "oversized V2 chunk");
        data.readings.sort_by_key(|s| s.0);
        ensure!(
            data.readings.windows(2).all(|s| s[0].1 <= s[1].0),
            "overlapping Tâi-lô readings"
        );
        let (frontend, encoding) = if tagged {
            // Word boundaries are advisory. A written Taiwanese word may be
            // outside the Mandarin inventory, so lack of segmentation is valid.
            let input = Input {
                text: data.input.text.clone(),
                overrides: vec![],
                no_lm_subst: false,
            };
            let segmented = self
                .prepare(&input, false, encoder, english, &mut mandarin)
                .ok();
            let groups = tw.groups(&chars, &data.readings, segmented.as_ref().map(|s| &s.0))?;
            let enc = encoder
                .artifact
                .char_encoding(&format!("{PREFIX}{}\n<|assistant_channel|>", input.text))?;
            ensure!(enc.len() <= MAX_FRAMES, "Taiwanese prompt too long");
            let words = tw.words(groups, |a| {
                covered(enc.get_offsets(), PREFIX.len() + a, true)
            })?;
            let prefix_token = words
                .first()
                .context("no Taiwan phone words")?
                .token
                .checked_sub(1)
                .context("missing Taiwanese prefix")?;
            (
                Frontend {
                    words,
                    prefix_token,
                    n_tokens: enc.len(),
                    lm_text: input.text,
                },
                enc,
            )
        } else {
            let mut protected = vec![false; chars.len()];
            for &(a, b, _) in &data.readings {
                protected[a..b].fill(true);
            }
            let mut input = Input {
                text: chars
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| {
                        if !protected[i] && c == '唸' {
                            '念'
                        } else {
                            c
                        }
                    })
                    .collect(),
                overrides: data.input.overrides,
                no_lm_subst: false,
            };
            // For words the Mandarin reader cannot spell, retry the marked
            // range with a one-character stand-in. Retain its prompt offsets.
            let (mut front, enc, _) = self
                .prepare(&input, false, encoder, english, &mut mandarin)
                .or_else(|_| {
                    input.text = input
                        .text
                        .chars()
                        .enumerate()
                        .map(|(i, c)| {
                            if protected[i]
                                && !c.is_whitespace()
                                && !"，、,：:；;。！？!?".contains(c)
                            {
                                '的'
                            } else {
                                c
                            }
                        })
                        .collect();
                    self.prepare(&input, false, encoder, english, &mut mandarin)
                })?;
            let mut replaced = vec![];
            let mut done = vec![false; data.readings.len()];
            for w in &front.words {
                let Some(k) = data
                    .readings
                    .iter()
                    .position(|&(a, b, _)| w.span.0 < b && w.span.1 > a)
                else {
                    continue;
                };
                if done[k] {
                    continue;
                }
                done[k] = true;
                let groups = tw.marked(&chars, &data.readings[k], true)?;
                replaced.extend(tw.words(groups, |c| {
                    Ok(front
                        .words
                        .iter()
                        .find(|word| word.span.0 <= c && c < word.span.1)
                        .unwrap_or(w)
                        .token)
                })?);
            }
            ensure!(done.iter().all(|v| *v), "unbound Tâi-lô reading");
            front
                .words
                .retain(|w| !protected[w.span.0..w.span.1].contains(&true));
            front.words.extend(replaced);
            front.words.sort_by_key(|w| w.span.0);
            (front, enc)
        };
        Ok(Request {
            text: data.input.text,
            tag: if tagged { TAG.into() } else { String::new() },
            frontend,
            encoding: Some(encoding),
            spans: data.spans,
            pauses: data.pauses,
            tail: if tagged { None } else { data.tail },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numeric_and_combining_tones_have_the_same_boundary() {
        let expected = vec![("ho2".to_owned(), true), ("tsiah8".to_owned(), false)];
        for text in ["hó-tsia̍h", "ho2-tsiah8", "HÓ-TSIAH8"] {
            assert_eq!(parse(text).unwrap(), expected);
        }
        assert_eq!(
            parse("to--siā kap o͘").unwrap(),
            vec![
                ("to1".to_owned(), false),
                ("sia7".to_owned(), false),
                ("kap4".to_owned(), false),
                ("oo1".to_owned(), false)
            ]
        );
        assert!(parse(" -123 ").is_err());
    }
}
