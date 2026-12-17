//! Local continuation for the PKU tokenizer. Match the pinned Dragonmapper
//! first-reading lookup, then let the same scored Rust reader handle both paths.
use super::super::binding::switch::{LanguageData, Pronunciations, Taiwanese};
use anyhow::{Context, Result, ensure};
use openformosa_rs_g2p::{
    Alphabet, MAX_BYTES, SYMBOL_BYTES,
    paths::{PHONE_BYTES, Phones, Pronunciation},
    reader::{ACOUSTIC_BYTES, Input, Inventory, Reader},
    rule::{RULE_BYTES, RuleData},
    syllable::{NeedTranscription, Reading, Syllables, TABLE_BYTES},
};
use std::{
    collections::{HashMap, VecDeque},
    fs,
    path::Path,
};

use onig::Regex;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Patterns {
    pinyin: String,
    zhuyin: String,
    punctuation: String,
    lowercase: String,
    vowels: String,
    #[serde(flatten)]
    taiwanese: LanguageData,
}

fn bytes(path: &Path, expected: usize) -> Result<Vec<u8>> {
    let meta = fs::metadata(path).with_context(|| format!("missing {}", path.display()))?;
    ensure!(
        meta.is_file() && meta.len() == expected as u64,
        "wrong size for {}",
        path.display()
    );
    let raw = fs::read(path)?;
    ensure!(raw.len() == expected, "incomplete {}", path.display());
    Ok(raw)
}

fn checked(dir: &Path, name: &str, pin: &Value) -> Result<Vec<u8>> {
    let entry = &pin["files"][name];
    let data = bytes(
        &dir.join(name),
        entry["bytes"].as_u64().context("missing frontend size")? as usize,
    )?;
    ensure!(
        crate::sha256(&data) == entry["sha256"],
        "wrong digest for {name}"
    );
    Ok(data)
}

fn dictionary(data: Vec<u8>) -> Result<HashMap<String, String>> {
    std::str::from_utf8(&data)?
        .lines()
        .map(|line| {
            let (k, v) = line.split_once('\t').context("missing pinyin reading")?;
            Ok((k.to_owned(), v.split('/').next().unwrap().to_owned()))
        })
        .collect()
}

struct Dictionary {
    punctuation: String,
    lowercase: String,
    vowels: String,
    words: HashMap<String, String>,
    chars: HashMap<String, String>,
}

impl Dictionary {
    fn spelling(&self, word: &str) -> String {
        let mut out = String::new();
        let mut rest = word;
        while !rest.is_empty() {
            let stop = rest
                .find(|c| c == ' ' || self.punctuation.contains(c))
                .unwrap_or(rest.len());
            let (part, suffix) = rest.split_at(stop);
            if let Some(reading) = self.words.get(part) {
                out.push_str(reading);
            } else {
                for c in part.chars() {
                    if let Some(r) = self.chars.get(&*c.encode_utf8(&mut [0; 4])) {
                        if r.starts_with(|v: char| self.vowels.contains(v))
                            && out.ends_with(|x: char| self.lowercase.contains(x))
                        {
                            out.push('\'');
                        }
                        out.push_str(r);
                    } else {
                        out.push(c);
                    }
                }
            }
            let Some(c) = suffix.chars().next() else {
                break;
            };
            out.push(c);
            rest = &suffix[c.len_utf8()..];
        }
        out.to_lowercase()
    }
}

pub(super) struct MandarinReader {
    alphabet: Alphabet,
    phones: Phones,
    inventory: Inventory,
    rule: RuleData,
    syllables: Syllables,
    dictionary: Dictionary,
    pinyin: Regex,
    zhuyin: Regex,
    // The release uses the original word across both integer and OOV requests.
    cache: VecDeque<(String, Vec<String>)>,
}

impl MandarinReader {
    pub(super) fn load(root: &Path, bundle: &Path) -> Result<(Self, Taiwanese)> {
        let pin: Value = serde_json::from_str(include_str!(
            "../../../../../references/bluemagpie-v2-native.json"
        ))?;
        let dir = root.join("magpie-v2-native");
        let patterns: Patterns = serde_json::from_slice(&checked(&dir, "frontend.json", &pin)?)?;
        let dictionary = Dictionary {
            words: dictionary(checked(&dir, "hanzi_pinyin_words.tsv", &pin)?)?,
            chars: dictionary(checked(&dir, "hanzi_pinyin_characters.tsv", &pin)?)?,
            punctuation: patterns.punctuation,
            lowercase: patterns.lowercase,
            vowels: patterns.vowels,
        };
        let mfa = bundle.join("third_party/mfa_mandarin");
        let dir = mfa.join("g2p/mandarin_taiwan_mfa");
        let symbols = bytes(&dir.join("graphemes.sym"), SYMBOL_BYTES)?;
        let phones = bytes(&dir.join("phones.sym"), PHONE_BYTES)?;
        let rule = RuleData::load(
            &bytes(&root.join("magpie-v2-g2p-rule/rule.bin"), RULE_BYTES)?,
            &symbols,
            &phones,
        )?;
        Ok((
            Self {
                alphabet: Alphabet::load(&symbols)?,
                phones: Phones::load(&phones)?,
                inventory: Inventory::load(&bytes(
                    &mfa.join("acoustic/meta.json"),
                    ACOUSTIC_BYTES,
                )?)?,
                rule,
                syllables: Syllables::load(&bytes(
                    &root.join("magpie-v2-syllable/syllables.json"),
                    TABLE_BYTES,
                )?)?,
                dictionary,
                pinyin: Regex::new(&patterns.pinyin)?,
                zhuyin: Regex::new(&patterns.zhuyin)?,
                cache: VecDeque::new(),
            },
            Taiwanese::load(bundle, patterns.taiwanese)?,
        ))
    }

    fn reader(&self) -> Reader<'_> {
        Reader {
            alphabet: &self.alphabet,
            phones: &self.phones,
            inventory: &self.inventory,
            rule: self.rule.view(),
        }
    }

    fn generate(&mut self, word: &str, integer: bool) -> Result<Vec<String>> {
        ensure!(
            !word.is_empty() && word.len() <= MAX_BYTES && !word.contains(char::is_whitespace),
            "invalid Mandarin word"
        );
        if let Some(i) = self.cache.iter().position(|(k, _)| k == word) {
            let entry = self.cache.remove(i).unwrap();
            let result = entry.1.clone();
            self.cache.push_back(entry);
            return Ok(result);
        }
        let reader = self.reader();
        let variants = if integer {
            reader.read(Input::Integer(word))?
        } else {
            let text = self.dictionary.spelling(word);
            ensure!(
                !text.is_empty() && text.len() <= MAX_BYTES,
                "invalid pinyin spelling"
            );
            if text.contains(' ') {
                let mut parts = vec![];
                let mut count = 1;
                for token in text.split_whitespace() {
                    let paths = reader.read(Input::Pinyin(token))?;
                    count *= paths.len();
                    ensure!(count <= 2, "unsupported Mandarin combination count");
                    parts.push(paths);
                }
                combine(parts)?
            } else {
                reader.read(Input::Pinyin(&text))?
            }
        };
        let result: Vec<_> = variants
            .into_iter()
            .map(|p| p.text.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        ensure!(
            (1..=2).contains(&result.len()) && result.iter().all(|p| !p.is_empty()),
            "invalid pronunciation count"
        );
        if self.cache.len() == 20_000 {
            self.cache.pop_front();
        }
        self.cache.push_back((word.to_owned(), result.clone()));
        Ok(result)
    }

    pub(super) fn answer(
        &mut self,
        syllables: &[String],
        integers: &[String],
        oov: &[&str],
    ) -> Result<Pronunciations> {
        let syllables = syllables
            .iter()
            .map(|token| {
                let r = self
                    .syllable(token)
                    .context("unsupported Mandarin syllable")?;
                Ok((r.phones, r.homophone))
            })
            .collect::<Result<_>>()?;
        let integers = integers
            .iter()
            .map(|word| self.generate(word, true))
            .collect::<Result<_>>()?;
        let oov = oov
            .iter()
            .map(|word| self.generate(word, false))
            .collect::<Result<_>>()?;
        Ok(Pronunciations {
            syllables,
            integers,
            oov,
        })
    }
}

// At most one part may have two alternatives. Keep the product order for ties.
fn combine(parts: Vec<Vec<Pronunciation>>) -> Result<Vec<Pronunciation>> {
    ensure!(!parts.is_empty(), "empty pronunciation");
    let n = parts.iter().map(Vec::len).max().unwrap();
    let mut result = vec![];
    for i in 0..n {
        let mut text = String::new();
        let mut score = 0.;
        for alternatives in &parts {
            let path = &alternatives[if alternatives.len() == 1 { 0 } else { i }];
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&path.text);
            ensure!(text.len() <= MAX_BYTES, "excess Mandarin pronunciation");
            score += path.score;
        }
        result.push(Pronunciation { text, score });
    }
    if parts.len() > 1 {
        result.sort_by(|a, b| a.score.total_cmp(&b.score));
    }
    Ok(result)
}

// The ordinary table is authoritative. Only the explicit "needs transcription"
// result permits this path. An invalid phone or tone must remain an error.
impl MandarinReader {
    fn syllable(&self, token: &str) -> Result<Reading> {
        let reader = self.reader();
        match self.syllables.read(token, &reader) {
            Err(e) if e.is::<NeedTranscription>() => {}
            other => return other,
        }
        let numbered = if token.starts_with(|c: char| !c.is_ascii() && c != 'ü') {
            let mut out = String::new();
            let mut last = 0;
            for (a, b) in self.zhuyin.find_iter(token) {
                out.push_str(&token[last..a]);
                out.push_str(
                    self.syllables
                        .numbered(&token[a..b])
                        .context("unrecognized Zhuyin syllable")?,
                );
                last = b;
            }
            out.push_str(&token[last..]);
            out
        } else {
            token.replace('v', "ü").replace("u:", "ü")
        };
        let base = numbered
            .trim_end_matches(|c| matches!(c, '0'..='5'))
            .replace('ü', "v");
        let spelling = accented(&self.pinyin, &format!("{base}1"));
        self.syllables.resolve(&numbered, Some(&spelling), &reader)
    }
}

// Preserve unmatched characters for the alphabet check. Joined overrides can
// contain several syllables. Only a syllable with a digit gets an accent.
fn accented(regex: &Regex, input: &str) -> String {
    let mut out = String::new();
    let mut last = 0;
    for (a, b) in regex.find_iter(input) {
        out.push_str(&input[last..a]);
        let token = &input[a..b];
        if a == last && a > 0 && token.starts_with(['a', 'e', 'i', 'o', 'u', 'ü']) {
            out.push('\'');
        }
        last = b;
        let tone = token.as_bytes()[token.len() - 1];
        let numbered = matches!(tone, b'0'..=b'5');
        let body = token[..token.len() - usize::from(numbered)].replace('v', "ü");
        let vowel = ['a', 'e', 'o']
            .into_iter()
            .find(|&c| body.contains(c))
            .or_else(|| body.chars().rev().find(|&c| "iuü".contains(c)));
        let Some(v) = vowel else {
            out.push_str(token);
            continue;
        };
        if numbered && matches!(tone, b'1'..=b'4') {
            let tones = match v {
                'a' => "āáǎà",
                'e' => "ēéěè",
                'i' => "īíǐì",
                'o' => "ōóǒò",
                'u' => "ūúǔù",
                _ => "ǖǘǚǜ",
            };
            let marked = tones.chars().nth((tone - b'1') as usize).unwrap();
            out.extend(body.chars().map(|c| if c == v { marked } else { c }));
        } else {
            out.push_str(&body);
        }
    }
    out.push_str(&input[last..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_prefers_first_word_then_letters() {
        let dict = Dictionary {
            punctuation: "。".into(),
            lowercase: "n".into(),
            vowels: "ā".into(),
            words: dictionary("重行\tChóngháng/zhòngxíng\n".as_bytes().to_vec()).unwrap(),
            chars: dictionary("新\txin\n安\tān\n".as_bytes().to_vec()).unwrap(),
        };
        assert_eq!(dict.spelling("重行。新安 x"), "chóngháng。xin'ān x");
    }

    #[test]
    fn accents_keep_unmatched_characters_and_joined_syllables() {
        let re = Regex::new("(?:ni|hao|an|liu|lv)[0-5]?").unwrap();
        assert_eq!(accented(&re, "nihao1/an4liu2lv3!"), "nihāo/ànliúlǚ!");
        assert_eq!(accented(&re, "ni3an1"), "nǐ'ān");
    }
}
