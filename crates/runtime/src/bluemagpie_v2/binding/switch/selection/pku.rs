//! PKU rules shared by the host-assisted and fully local tokenizer paths.
use super::{
    Alias, Candidates, Selector, checked,
    spans::{Token, identity_in_unicode_15},
};
use crate::bluemagpie_v2::plain::whitespace;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashMap, path::Path};

pub struct NativePku {
    pub(super) rules: PkuRules,
    pub tokenizer: openformosa_rs_pku::Tokenizer,
}

impl NativePku {
    pub fn load(rules: &Path, features: &Path, model: &Path) -> Result<Self> {
        let table: Value = serde_json::from_str(include_str!(
            "../../../../../../../references/bluemagpie-v2-features.json"
        ))?;
        let pin: Value = serde_json::from_str(include_str!(
            "../../../../../../../references/bluemagpie-v2-tokenizer.json"
        ))?;
        let weights = |name| -> Result<Vec<f64>> {
            let data = checked(model, name, &pin)?;
            let (values, tail) = data.as_chunks::<8>();
            ensure!(tail.is_empty(), "unaligned PKU weights");
            Ok(values.iter().copied().map(f64::from_le_bytes).collect())
        };
        Ok(Self {
            rules: PkuRules::load(rules)?,
            tokenizer: openformosa_rs_pku::Tokenizer::from_verified(
                checked(features, "features.bin", &table)?,
                checked(model, "dictionary.bin", &pin)?,
                weights("cut.f64")?,
                weights("postag.f64")?,
            )?,
        })
    }

    pub(super) fn codes(&self, input: &Input, stats: &mut [usize; 3]) -> Result<Vec<u32>> {
        let tokens = self.tokenizer.cut(&input.text)?;
        stats[0] += tokens.runs;
        stats[1] += usize::from(!tokens.pairs.is_empty());
        stats[2] += tokens.removed;
        Ok(tokens
            .pairs
            .into_iter()
            .map(|(word, tag)| {
                (word.chars().count() as u32) * 4
                    + match tag {
                        "w" => 1,
                        "m" => 2,
                        _ => 0,
                    }
            })
            .collect())
    }
}

pub struct PkuRules {
    traditional: HashMap<char, char>,
}

pub(super) struct Input {
    pub text: String,
    restore: bool,
}

fn lower(word: &str) -> String {
    // Whole-word casing handles final sigma. Unicode 15 unassigned characters
    // are uncased boundaries, even if the toolchain now gives them a case.
    let mut out = String::new();
    let mut start = 0;
    for (i, c) in word
        .char_indices()
        .filter(|(_, c)| identity_in_unicode_15(*c))
    {
        out.push_str(&word[start..i].to_lowercase());
        out.push(c);
        start = i + c.len_utf8();
    }
    out.push_str(&word[start..].to_lowercase());
    out
}

const OPEN: &[char] = &['<', '(', '{', '['];
const CLOSE: &[char] = &['>', ')', '}', ']'];
const CONNECT: &[char] = &['-', '_', '~'];

// The release looks for the first adjacent closing and opening delimiter
// inside a PKU token, before testing the ordinary join conditions.
fn append(words: &mut Vec<String>, mut word: &str, tag: u32) {
    if tag == 1 && !matches!(word, "<" | "(" | "{" | "[") {
        return;
    }
    if let Some(last) = words.last_mut() {
        if let Some(i) = word
            .as_bytes()
            .windows(2)
            .position(|p| CLOSE.contains(&(p[0] as char)) && OPEN.contains(&(p[1] as char)))
        {
            // Both delimiters are ASCII, so the split is a UTF-8 boundary.
            last.push_str(&word[..=i]);
            word = &word[i + 1..];
        } else if !last.ends_with(CLOSE)
            && (last.starts_with(OPEN)
                || last.ends_with(CONNECT)
                || word.ends_with(CLOSE)
                || word.starts_with(CONNECT))
        {
            last.push_str(word);
            return;
        }
    }
    if tag == 2 {
        words.extend(word.chars().map(|c| c.to_string()));
    } else {
        words.push(word.to_owned());
    }
}

impl PkuRules {
    pub fn load(dir: &Path) -> Result<Self> {
        let pin: Value = serde_json::from_str(include_str!(
            "../../../../../../../references/bluemagpie-v2-pku.json"
        ))?;
        let traditional: HashMap<char, char> =
            serde_json::from_slice(&checked(dir, "traditional.json", &pin)?)?;
        ensure!(
            traditional.len() == pin["traditional"],
            "wrong V2 traditional map size"
        );
        Ok(Self { traditional })
    }

    pub(super) fn prepare(text: &str, selector: &Selector) -> Input {
        let mut restore = false;
        let text = text
            .chars()
            .map(|c| {
                if matches!(c, '·' | ',' | '!' | '"' | '～' | '?' | '•' | '‧') {
                    return ' ';
                }
                let s = selector.lex.simplified.get(&c).copied().unwrap_or(c);
                restore |= c != s;
                s
            })
            .collect();
        Input { text, restore }
    }

    fn words(&self, input: &Input, codes: Vec<u32>) -> Result<Vec<String>> {
        let mut rest = input.text.as_str();
        let mut words = Vec::new();
        for code in codes {
            // High bits count Unicode scalars. Low bits distinguish the
            // two POS classes consumed by ChineseTokenizer from all others.
            let (len, tag) = (code >> 2, code & 3);
            ensure!(len > 0 && tag != 3, "invalid PKU length or POS class");
            rest = rest.trim_start_matches(whitespace);
            let mut chars = rest.chars();
            for _ in 0..len {
                ensure!(
                    !whitespace(chars.next().context("PKU length exceeds input")?),
                    "PKU crosses space"
                );
            }
            let end = rest.len() - chars.as_str().len();
            append(&mut words, &rest[..end], tag);
            rest = &rest[end..];
        }
        ensure!(rest.chars().all(whitespace), "incomplete PKU segmentation");
        for word in &mut words {
            if input.restore {
                *word = word
                    .chars()
                    .map(|c| self.traditional.get(&c).copied().unwrap_or(c))
                    .collect();
            }
            *word = lower(word);
        }
        Ok(words)
    }

    pub(super) fn align(
        &self,
        selector: &Selector,
        source: &str,
        input: &Input,
        codes: Vec<u32>,
    ) -> Result<Vec<Alias>> {
        let tokens = self
            .words(input, codes)?
            .into_iter()
            .map(|word| {
                // Leave an empty generated list only until alignment removes
                // punctuation and the single batched G2P reply fills all OOVs.
                let options = selector.lex.words.get(&word).map_or_else(
                    || Candidates::Generated(Vec::new()),
                    |v| Candidates::Lookup(v.len()),
                );
                Token::Spoken(word, options)
            })
            .collect();
        selector.align(source, tokens)
    }

    pub(super) fn complete(
        segments: &mut [Vec<Alias>],
        mut ask: impl FnMut(Value) -> Result<Vec<u8>>,
    ) -> Result<()> {
        let mut pending = Vec::new();
        for Alias(_, word, options) in segments.iter_mut().flatten() {
            if let Candidates::Generated(phones) = options {
                pending.push((word.as_deref().context("missing PKU word")?, phones));
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Pronunciations {
            oov: Vec<Vec<String>>,
        }
        let words: Vec<_> = pending.iter().map(|(w, _)| *w).collect();
        let response: Pronunciations = serde_json::from_slice(&ask(json!({"oov": words}))?)?;
        ensure!(
            response.oov.len() == pending.len(),
            "wrong PKU G2P reply count"
        );
        for ((_, dst), variants) in pending.into_iter().zip(response.oov) {
            ensure!(
                (1..=2).contains(&variants.len()),
                "wrong PKU G2P variant count"
            );
            *dst = variants;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs::File,
        io::{BufRead, BufReader},
        path::PathBuf,
    };

    fn rules() -> PkuRules {
        PkuRules {
            traditional: HashMap::from([('台', '颱'), ('湾', '灣')]),
        }
    }

    fn input(text: &str) -> Input {
        Input {
            text: text.into(),
            restore: false,
        }
    }

    #[test]
    fn restore_only_when_simplification_changed_input() -> Result<()> {
        let mut value = input("台湾");
        assert_eq!(rules().words(&value, vec![8])?, ["台湾"]);
        value.restore = true;
        assert_eq!(rules().words(&value, vec![8])?, ["颱灣"]);
        Ok(())
    }

    #[test]
    fn case_and_scalar_boundaries() -> Result<()> {
        assert_eq!(
            rules().words(&input("𠀀 İ\u{1c}ΟΣ\u{3000}A\u{1c89}"), vec![4, 4, 8, 8])?,
            ["𠀀", "i\u{307}", "ος", "a\u{1c89}"]
        );
        assert!(rules().words(&input("   "), vec![])?.is_empty());
        Ok(())
    }

    #[test]
    fn filter_join_then_split() -> Result<()> {
        let r = rules();
        assert_eq!(
            r.words(&input("。二十五人。"), vec![5, 14, 4, 5])?,
            ["二", "十", "五", "人"]
        );
        assert_eq!(r.words(&input("甲-二十"), vec![4, 4, 10])?, ["甲-二十"]);
        assert_eq!(
            r.words(&input("[甲][乙]"), vec![5, 4, 8, 4, 4])?,
            ["[甲]", "[乙]"]
        );
        assert_eq!(
            r.words(&input("(甲)-乙"), vec![5, 4, 4, 4, 4])?,
            ["(甲)", "-乙"]
        );
        Ok(())
    }

    #[test]
    fn reject_truncated_cross_space_reserved_and_extra_codes() {
        for codes in [
            vec![],
            vec![0],
            vec![1],
            vec![2],
            vec![7],
            vec![4],
            vec![8],
            vec![4, 4, 4],
            vec![u32::MAX - 3],
        ] {
            assert!(rules().words(&input("甲 乙"), codes).is_err());
        }
    }

    fn missing(word: &str) -> Alias {
        Alias((0, 1), Some(word.into()), Candidates::Generated(Vec::new()))
    }

    #[test]
    fn batch_only_unknown_words_in_source_order() -> Result<()> {
        let mut parts = vec![vec![Alias(
            (0, 1),
            Some("甲".into()),
            Candidates::Lookup(1),
        )]];
        PkuRules::complete(&mut parts, |_| panic!("unnecessary callback"))?;
        parts[0].push(missing("乙"));
        parts.push(vec![missing("丙"), missing("乙")]);
        let mut calls = 0;
        PkuRules::complete(&mut parts, |q| {
            calls += 1;
            assert_eq!(q, json!({"oov":["乙","丙","乙"]}));
            Ok(serde_json::to_vec(
                &json!({"oov":[["a","b"],["c"],["a","b"]]}),
            )?)
        })?;
        assert_eq!(calls, 1);
        assert!(matches!(&parts[1][0].2,Candidates::Generated(v) if v==&["c"]));
        Ok(())
    }

    #[test]
    fn reject_missing_or_malformed_pronunciations() {
        for reply in [
            json!({}),
            json!({"oov":[]}),
            json!({"oov":[[],["a"]]}),
            json!({"oov":[[]]}),
            json!({"oov":[["a","b","c"]]}),
            json!({"oov":[["a"]],"extra":1}),
        ] {
            assert!(
                PkuRules::complete(&mut [vec![missing("甲")]], |_| Ok(serde_json::to_vec(
                    &reply
                )?))
                .is_err()
            );
        }
    }

    fn merged(model: &openformosa_rs_pku::Tokenizer, words: &[String]) -> Result<Vec<String>> {
        let text = words.concat();
        let mut len = 0;
        let mut ends = words
            .iter()
            .map(|word| {
                len += word.len();
                len
            })
            .collect();
        model.merge(&text, &mut ends)?;
        let mut start = 0;
        Ok(ends
            .into_iter()
            .map(|end| {
                let word = text[start..end].to_owned();
                start = end;
                word
            })
            .collect())
    }

    #[test]
    #[ignore = "needs the pinned V2 tokenizer and D47 local capture"]
    fn release_native_tokenizer() -> Result<()> {
        let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local");
        let dir = std::env::var_os("OPENFORMOSA_TOKENIZER_PROBES")
            .map(PathBuf::from)
            .unwrap_or_else(|| local.join("magpie-tokenizer"));
        let model = NativePku::load(
            &local.join("magpie-v2-pku"),
            &local.join("magpie-v2-features"),
            &local.join("magpie-v2-tokenizer"),
        )?
        .tokenizer;
        let mut changed = 0;
        let mut cases = 0;
        let mut parts = 0;
        let mut words = 0;
        type Run = (Vec<String>, Vec<String>);
        type Cut = (String, usize, String, Vec<Run>, Vec<(String, String)>);
        for line in BufReader::new(File::open(dir.join("cuts.jsonl"))?).lines() {
            let (group, i, text, runs, pairs): Cut = serde_json::from_str(&line?)?;
            let mut removed = 0;
            for (before, after) in &runs {
                let run = before.concat();
                let mut start = 0;
                let expected: Vec<_> = before
                    .iter()
                    .map(|w| {
                        start += w.len();
                        start
                    })
                    .collect();
                assert_eq!(model.segment(&run)?, expected, "raw boundaries {group}/{i}");
                assert_eq!(merged(&model, before)?, *after, "merged words {group}/{i}");
                changed += usize::from(before != after);
                removed += before.len() - after.len();
            }
            let result = model.cut(&text)?;
            assert_eq!((result.runs, result.removed), (runs.len(), removed));
            assert_eq!(
                json!(result.pairs),
                json!(pairs),
                "tagged words {group}/{i}"
            );
            parts += runs.len();
            words += pairs.len();
            cases += 1;
            if cases == 280 {
                assert_eq!((parts, words, changed), (292, 621, 22));
            }
        }
        assert_eq!((cases, parts, words, changed), (1304, 3191, 5533, 973));
        let mut forced = 0;
        let mut altered = 0;
        for line in BufReader::new(File::open(dir.join("merges.jsonl"))?).lines() {
            let (before, after): Run = serde_json::from_str(&line?)?;
            assert_eq!(merged(&model, &before)?, after, "forced {forced}");
            forced += 1;
            altered += usize::from(before != after);
        }
        assert_eq!((forced, altered), (2048, 1912));
        for mut ends in [vec![], vec![0, 6], vec![1, 6], vec![3, 3, 6], vec![3, 7]] {
            assert!(model.merge("你好", &mut ends).is_err());
        }
        assert!(
            model
                .cut(&"a".repeat(openformosa_rs_pku::MAX_NODES + 1))
                .is_err()
        );
        eprintln!(
            "verified PKU inputs={cases} segments={parts} changed={changed} words={words} forced={forced} changed={altered}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "needs the pinned reading tables, PKU map and local reference captures"]
    fn release_tokenizer() -> Result<()> {
        let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local");
        let dir = std::env::var_os("OPENFORMOSA_PKU_PROBES")
            .map(PathBuf::from)
            .unwrap_or_else(|| local.join("magpie-pku"));
        let selector = Selector::load(&local.join("magpie-v2-reading"))?;
        let rules = PkuRules::load(&local.join("magpie-v2-pku"))?;
        let mut total = 0;
        for line in BufReader::new(File::open(dir.join("rules.jsonl"))?).lines() {
            let row: Value = serde_json::from_str(&line?)?;
            let text = row["text"].as_str().unwrap();
            let prepared = PkuRules::prepare(text, &selector);
            assert_eq!(row["simple"], prepared.text, "PKU input {total}");
            let words = rules.words(&prepared, serde_json::from_value(row["codes"].clone())?)?;
            assert_eq!(
                row["tokens"],
                json!(words),
                "PKU output {total} for {text:?}"
            );
            total += 1;
        }
        assert_eq!(total, 2328);
        eprintln!("release PKU inputs and outputs={total}");
        Ok(())
    }
}
