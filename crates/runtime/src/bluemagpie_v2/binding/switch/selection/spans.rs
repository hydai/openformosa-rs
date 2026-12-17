//! Map the pinned Mandarin tokenizer's output back to the original substring.
//! NFKC is per input scalar, except when checking the punctuation allowlist.
use super::{Alias, Candidates, Selector};
use crate::bluemagpie_v2::plain::whitespace;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::HashMap;
use unicode_general_category::{GeneralCategory as G, get_general_category};
use unicode_normalization::UnicodeNormalization;

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Token {
    Spoken(String, Candidates),
    Unpronounced(String),
}

fn punctuation(word: &str) -> bool {
    const ALLOWED: &str = r#".,、。!?;:，！？；："'“”‘’「」『』()（）[]【】〔〕〈〉《》…⋯—–-"#;
    !word.is_empty() && word.nfkc().all(|c| ALLOWED.contains(c))
}

fn dropped(c: char) -> bool {
    whitespace(c)
        || matches!(
            get_general_category(c),
            G::ClosePunctuation
                | G::ConnectorPunctuation
                | G::DashPunctuation
                | G::FinalPunctuation
                | G::InitialPunctuation
                | G::OpenPunctuation
                | G::OtherPunctuation
                | G::LineSeparator
                | G::ParagraphSeparator
                | G::SpaceSeparator
        )
}

// The pinned Python uses Unicode 15.0. These unassigned ranges include
// every scalar whose later NFKC, lowercase or category changes this fold.
// release_unicode compares all scalars against capture_magpie_spans.py.
pub(super) fn identity_in_unicode_15(c: char) -> bool {
    matches!(c as u32,
        0x558 | 0x58b..=0x58c | 0x1b4e..=0x1b4f | 0x1b7f | 0x1c89 | 0x209d..=0x209f |
        0xa7cb..=0xa7ce | 0xa7d2 | 0xa7d4 | 0xa7da..=0xa7f1 | 0xab6c..=0xab6d |
        0x107bb..=0x107bf | 0x10d50..=0x10d6e | 0x113d4..=0x113d8 | 0x11be1 |
        0x16d6d..=0x16d6f | 0x16ea0..=0x16eb8 | 0x1b123..=0x1b126 | 0x1ccd6..=0x1ccf9 |
        0x1d6a6 | 0x1df40..=0x1df95 | 0x1dfcd..=0x1dfff | 0x1e5ff)
}

fn normalized(text: &str, simplified: &HashMap<char, char>) -> (Vec<char>, Vec<usize>) {
    let mut spelling = Vec::with_capacity(text.len());
    let mut positions = Vec::with_capacity(text.len());
    for (i, raw) in text.chars().enumerate() {
        if identity_in_unicode_15(raw) {
            spelling.push(raw);
            positions.push(i);
            continue;
        }
        for c in std::iter::once(raw).nfkc() {
            let c = simplified.get(&c).copied().unwrap_or(c);
            if !dropped(c) {
                // The original indexes before lowercasing. A lowercase
                // expansion, unlike an NFKC expansion, has just one position.
                spelling.extend(c.to_lowercase());
                positions.push(i);
            }
        }
    }
    (spelling, positions)
}

fn align(text: &str, tokens: Vec<Token>, simplified: &HashMap<char, char>) -> Result<Vec<Alias>> {
    let (spelling, positions) = normalized(text, simplified);
    let mut words = Vec::with_capacity(tokens.len());
    let mut cursor = 0;
    for token in tokens {
        let (word, options) = match token {
            Token::Spoken(w, c) => (w, Some(c)),
            Token::Unpronounced(w) => (w, None),
        };
        ensure!(
            !word.is_empty() && !word.chars().any(whitespace),
            "invalid Mandarin token"
        );
        let (key, _) = normalized(&word, simplified);
        if key.is_empty() && punctuation(&word) {
            continue;
        }
        ensure!(
            !key.is_empty() && spelling[cursor..].starts_with(&key),
            "tokenized_word_original_span_mismatch"
        );
        let end = cursor + key.len();
        let start = *positions
            .get(cursor)
            .context("missing Mandarin word start")?;
        let stop = positions
            .get(end - 1)
            .context("missing Mandarin word end")?
            + 1;
        let candidates = options.context("missing Mandarin pronunciation")?;
        ensure!(
            !matches!(candidates, Candidates::Integer(_)),
            "unexpected Mandarin integer token"
        );
        words.push(Alias((start, stop), Some(word), candidates));
        cursor = end;
    }
    ensure!(
        cursor == spelling.len(),
        "original_characters_not_fully_mapped"
    );
    Ok(words)
}

impl Selector {
    pub(super) fn align(&self, text: &str, tokens: Vec<Token>) -> Result<Vec<Alias>> {
        align(text, tokens, &self.lex.simplified)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::{
        fs::File,
        io::{BufRead, BufReader},
        path::{Path, PathBuf},
    };

    fn spoken(word: &str) -> Token {
        Token::Spoken(word.into(), Candidates::Lookup(1))
    }

    #[test]
    fn original_keys_survive_alignment_and_repetition() -> Result<()> {
        let map = HashMap::from([('颱', '台'), ('臺', '台'), ('灣', '湾')]);
        let words = align(
            "「臺灣」\u{3000}台灣",
            vec![
                Token::Unpronounced("「".into()),
                spoken("颱灣"),
                Token::Unpronounced("」".into()),
                spoken("颱灣"),
            ],
            &map,
        )?;
        assert_eq!(words.len(), 2);
        assert_eq!((words[0].0, words[1].0), ((1, 3), (5, 7)));
        assert_eq!(words[0].1.as_deref(), Some("颱灣"));
        Ok(())
    }

    #[test]
    fn per_scalar_expansion_and_case_mapping() -> Result<()> {
        let map = HashMap::new();
        let words = align(
            "𠮷㍿。Ａﬃ",
            vec![spoken("𠮷"), spoken("株式会社"), spoken("affi")],
            &map,
        )?;
        assert_eq!(
            words.iter().map(|v| v.0).collect::<Vec<_>>(),
            [(0, 1), (1, 2), (3, 5)]
        );
        // Whole-string NFKC would compose the two source characters here.
        assert!(align("A\u{30a}", vec![spoken("Å")], &map).is_err());
        let (key, pos) = normalized("İ", &map);
        assert_eq!(key, ['i', '\u{307}']);
        assert_eq!(pos, [0]);
        assert!(align("İ", vec![spoken("İ")], &map).is_err());
        Ok(())
    }

    #[test]
    fn only_the_release_punctuation_is_skippable() {
        let map = HashMap::new();
        for mark in ["''", "...", "︙", "﹗", "（）"] {
            assert!(
                align(mark, vec![Token::Unpronounced(mark.into())], &map)
                    .unwrap()
                    .is_empty()
            );
        }
        for bad in ["%", "／", "＆", "_", "𠮷", "", "甲 乙"] {
            assert!(align(bad, vec![Token::Unpronounced(bad.into())], &map).is_err());
        }
    }

    #[test]
    fn unassigned_scalars_stay_unchanged() {
        let text = "\u{1c89}\u{1ccd6}\u{1e5ff}";
        let (key, pos) = normalized(text, &HashMap::new());
        assert_eq!(key.iter().collect::<String>(), text);
        assert_eq!(pos, [0, 1, 2]);
    }

    #[test]
    fn reject_wrong_order_extra_or_missing_content() {
        let map = HashMap::new();
        for invalid in [
            vec![],
            vec![spoken("甲")],
            vec![spoken("乙甲")],
            vec![spoken("甲乙"), spoken("乙")],
            vec![Token::Spoken("甲乙".into(), Candidates::Integer(vec![]))],
        ] {
            assert!(align("甲乙", invalid, &map).is_err());
        }
    }

    fn local() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local")
    }

    fn rows(file: &str) -> Result<impl Iterator<Item = std::io::Result<String>>> {
        let dir = std::env::var_os("OPENFORMOSA_SPAN_PROBES")
            .map(PathBuf::from)
            .unwrap_or_else(|| local().join("magpie-spans-v2"));
        Ok(BufReader::new(File::open(dir.join(file))?).lines())
    }

    #[test]
    #[ignore = "needs the local Unicode reference and D41 tables"]
    fn release_unicode() -> Result<()> {
        let s = Selector::load(&local().join("magpie-v2-reading"))?;
        let mut changed = HashMap::new();
        for line in rows("unicode.jsonl")? {
            let (n, text, len, skip): (u32, String, usize, bool) = serde_json::from_str(&line?)?;
            assert!(changed.insert(n, (text, len, skip)).is_none());
        }
        assert_eq!(changed.len(), 9714);
        let mut mismatch = Vec::new();
        let mut total = 0;
        for raw in (0..=0x10ffff).filter_map(char::from_u32) {
            let mut buf = [0; 4];
            let text = raw.encode_utf8(&mut buf);
            let (key, pos) = normalized(text, &s.lex.simplified);
            let skip = key.is_empty() && punctuation(text);
            let ok = match changed.get(&(raw as u32)) {
                Some((want, n, ignored)) => {
                    key.iter().copied().eq(want.chars()) && pos.len() == *n && skip == *ignored
                }
                None => key == [raw] && pos == [0] && !skip,
            };
            if !ok {
                mismatch.push(raw as u32);
            }
            total += 1;
        }
        assert_eq!(total, 1_112_064);
        assert!(mismatch.is_empty(), "Unicode differences: {mismatch:?}");
        eprintln!("release unicode={total} changed={}", changed.len());
        Ok(())
    }

    #[test]
    #[ignore = "needs the captured D42 segments and D41 tables"]
    fn release_segments() -> Result<()> {
        let s = Selector::load(&local().join("magpie-v2-reading"))?;
        let mut counts = (0, 0, 0);
        for line in rows("segments.jsonl")? {
            let row: Value = serde_json::from_str(&line?)?;
            let text = row["text"].as_str().unwrap();
            let (key, pos) = normalized(text, &s.lex.simplified);
            assert_eq!(json!(key.iter().collect::<String>()), row["spelling"]);
            assert_eq!(json!(pos), row["positions"]);
            let mut expected = row["packed"].as_array().unwrap().iter();
            let mut tokens = Vec::new();
            for (i, w) in row["tokens"].as_array().unwrap().iter().enumerate() {
                if row["skipped"].as_array().unwrap().contains(&json!(i)) {
                    tokens.push(Token::Unpronounced(w.as_str().unwrap().into()));
                    counts.2 += 1;
                } else {
                    let p = expected.next().unwrap();
                    assert_eq!(*w, p[1]);
                    tokens.push(serde_json::from_value(json!([w, p[2]]))?);
                }
                counts.1 += 1;
            }
            let words = s.align(text, tokens)?;
            let packed = row["packed"].as_array().unwrap();
            assert_eq!(words.len(), packed.len());
            for (alias, expected) in words.into_iter().zip(packed) {
                assert_eq!(json!(alias.0), expected[0]);
                assert_eq!(json!(alias.1), expected[1]);
                s.select(alias, &mut Default::default())?;
            }
            counts.0 += 1;
        }
        assert_eq!(counts, (226, 319, 29));
        eprintln!(
            "release segments={} tokens={} skipped={}",
            counts.0, counts.1, counts.2
        );
        Ok(())
    }
}
