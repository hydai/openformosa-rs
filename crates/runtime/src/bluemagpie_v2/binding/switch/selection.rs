//! Select ordered hypotheses from the release frontend or Rust integer plan.
//! Keep Frontend.best's two distinct word keys and first-wins tie breaking.
mod integers;
mod pku;
mod spans;
pub use integers::IntegerPlan;
pub use pku::{NativePku, PkuRules};

use super::{Answers, Entry, MAX_FRAMES, Reading, Span};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::HashMap, fs, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lexicon {
    words: HashMap<String, Vec<String>>,
    prob: HashMap<String, HashMap<String, f64>>,
    simplified: HashMap<char, char>,
}

// Keep one copy of the corpus plus a 32-bit offset per row. The export is
// sorted by (word, pronunciation) in Unicode order, also UTF-8 byte order.
struct Corpus {
    text: String,
    starts: Vec<u32>,
}

impl Corpus {
    fn new(text: String) -> Result<Self> {
        ensure!(
            text.len() <= u32::MAX as usize && text.ends_with('\n'),
            "invalid V2 counts"
        );
        let mut starts = vec![0];
        let mut previous = None;
        let mut pos = 0;
        for line in text.split_terminator('\n') {
            let (key, value) = line.rsplit_once('\t').context("missing count")?;
            let pair = key.split_once('\t').context("missing pronunciation")?;
            ensure!(
                !pair.0.is_empty()
                    && !pair.1.is_empty()
                    && !pair.1.contains('\t')
                    && previous.is_none_or(|p| p < pair)
                    && value.parse::<u32>()? > 0,
                "invalid or unordered V2 count"
            );
            previous = Some(pair);
            pos += line.len() + 1;
            starts.push(pos as u32);
        }
        Ok(Self { text, starts })
    }

    fn count(&self, word: &str, phones: &str) -> Option<u32> {
        let mut range = 0..self.starts.len() - 1;
        while range.start < range.end {
            let mid = range.start + range.len() / 2;
            let line = &self.text[self.starts[mid] as usize..self.starts[mid + 1] as usize - 1];
            let (key, n) = line.rsplit_once('\t')?;
            match key.split_once('\t')?.cmp(&(word, phones)) {
                std::cmp::Ordering::Less => range.start = mid + 1,
                std::cmp::Ordering::Greater => range.end = mid,
                std::cmp::Ordering::Equal => return n.parse().ok(),
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    DigitSequence,
    IntegerCardinal,
    IntegerCardinalLiangVariant,
}

// A dictionary reference carries the observed length; generated variants
// carry their actual phones. Only the integer lattice has per-variant kinds.
#[derive(Deserialize)]
#[serde(untagged)]
enum Candidates {
    Lookup(usize),
    Generated(Vec<String>),
    Integer(Vec<(Kind, String)>),
}

#[derive(Deserialize)]
struct Alias(Span, Option<String>, Candidates);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    segments: Vec<Vec<Alias>>,
    syllables: Vec<Reading>,
}

#[derive(Default, Serialize)]
pub(super) struct Counts {
    lookup: usize,
    generated: usize,
    single: usize,
    corpus: usize,
    dictionary: usize,
    first: usize,
    cardinal: usize,
    digits: usize,
}

impl Counts {
    // Private wire order matches FIELDS in native_magpie_reading.py.
    pub(super) fn fields(&self) -> [usize; 8] {
        [
            self.lookup,
            self.generated,
            self.single,
            self.corpus,
            self.dictionary,
            self.first,
            self.cardinal,
            self.digits,
        ]
    }
}

pub struct Selector {
    lex: Lexicon,
    corpus: Corpus,
}

fn checked(dir: &Path, name: &str, pin: &Value) -> Result<Vec<u8>> {
    let path = dir.join(name);
    let expected = &pin["files"][name];
    ensure!(
        fs::metadata(&path)?.len() == expected["bytes"],
        "wrong V2 Mandarin table size: {name}"
    );
    let data = fs::read(path)?;
    ensure!(
        crate::sha256(&data) == expected["sha256"],
        "wrong V2 Mandarin table digest: {name}"
    );
    Ok(data)
}

fn valid(p: &str) -> bool {
    !p.is_empty()
        && p.split(' ').all(|s| {
            !s.is_empty()
                && !s.chars().any(char::is_whitespace)
                && s != super::super::SIL
                && !s.starts_with("en_")
                && !s.starts_with("nan_")
        })
}

impl Selector {
    pub fn load(dir: &Path) -> Result<Self> {
        let pin: Value = serde_json::from_str(include_str!(
            "../../../../../../references/bluemagpie-v2-reading.json"
        ))?;
        let lex: Lexicon = serde_json::from_slice(&checked(dir, "lexicon.json", &pin)?)?;
        let corpus = Corpus::new(String::from_utf8(checked(dir, "counts.tsv", &pin)?)?)?;
        ensure!(
            lex.words.len() == pin["words"]
                && lex.prob.len() == pin["dictionary_words"]
                && lex.simplified.len() == pin["simplified"]
                && (corpus.starts.len() - 1) == pin["rows"]
                && lex.words.values().map(Vec::len).sum::<usize>() == pin["variants"],
            "wrong V2 Mandarin table counts"
        );
        Ok(Self { lex, corpus })
    }

    fn best(&self, word: &str, readings: &[String], counts: &mut Counts) -> usize {
        if readings.len() == 1 {
            counts.single += 1;
            return 0;
        }
        // Corpus keys are the original normalized words. An absent
        // pronunciation does not compete with any observed variant.
        let mut best = None;
        for (i, p) in readings.iter().enumerate() {
            if let Some(n) = self.corpus.count(word, p)
                && best.is_none_or(|(_, prior)| n > prior)
            {
                best = Some((i, n));
            }
        }
        if let Some((i, _)) = best {
            counts.corpus += 1;
            return i;
        }
        let simple: String = word
            .chars()
            .map(|c| self.lex.simplified.get(&c).copied().unwrap_or(c))
            .collect();
        let mut index = 0;
        let mut score = 0.;
        if let Some(prob) = self.lex.prob.get(&simple) {
            for (i, p) in readings.iter().enumerate() {
                if let Some(&v) = prob.get(p)
                    && v > score
                {
                    index = i;
                    score = v;
                }
            }
        }
        if score > 0. {
            counts.dictionary += 1;
        } else {
            counts.first += 1;
        }
        index
    }

    fn select(&self, alias: Alias, counts: &mut Counts) -> Result<Entry> {
        let Alias(span, word, options) = alias;
        let (n_candidates, phones) = match (word.as_deref(), &options) {
            (Some(w), Candidates::Lookup(n)) => {
                let list = self
                    .lex
                    .words
                    .get(w)
                    .context("unknown Mandarin dictionary word")?;
                ensure!(*n == list.len() && *n > 0, "Mandarin candidate count drift");
                counts.lookup += 1;
                (*n, &list[self.best(w, list, counts)])
            }
            (Some(w), Candidates::Generated(list)) => {
                ensure!(
                    !w.is_empty()
                        && !self.lex.words.contains_key(w)
                        && !list.is_empty()
                        && list.len() < MAX_FRAMES
                        && list.iter().all(|p| valid(p)),
                    "invalid Mandarin G2P variants"
                );
                counts.generated += 1;
                (list.len(), &list[self.best(w, list, counts)])
            }
            (None, Candidates::Integer(list)) => {
                ensure!(
                    !list.is_empty()
                        && list.len() < MAX_FRAMES
                        && list.iter().all(|(_, p)| valid(p)),
                    "invalid Mandarin integer variants"
                );
                let i = if let Some(i) = list.iter().position(|(k, _)| *k == Kind::IntegerCardinal)
                {
                    counts.cardinal += 1;
                    i
                } else {
                    counts.digits += 1;
                    0
                };
                (list.len(), &list[i].1)
            }
            _ => bail!("wrong Mandarin candidate kind"),
        };
        let phones = phones.split(' ').map(str::to_owned).collect();
        Ok(Entry {
            span,
            word,
            n_candidates,
            phones,
        })
    }

    pub fn resolve(&self, bytes: &[u8]) -> Result<Answers> {
        self.resolve_batch(serde_json::from_slice(bytes)?)
    }

    fn resolve_batch(&self, batch: Batch) -> Result<Answers> {
        let mut counts = Counts::default();
        let mut segments = Vec::with_capacity(batch.segments.len());
        for segment in batch.segments {
            let words = segment
                .into_iter()
                .map(|a| self.select(a, &mut counts))
                .collect::<Result<_>>()?;
            segments.push(words);
        }
        Ok(Answers {
            segments,
            syllables: batch.syllables,
            selection: Some(counts),
            tokenizer: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{BufRead, BufReader};

    fn fixture() -> Selector {
        Selector {
            lex: Lexicon {
                words: HashMap::from([("臺".into(), vec!["a".into(), "b".into()])]),
                prob: HashMap::from([(
                    "台".into(),
                    HashMap::from([("a".into(), 0.2), ("b".into(), 0.9), ("c".into(), 0.9)]),
                )]),
                simplified: HashMap::from([('臺', '台')]),
            },
            corpus: Corpus::new("台\ta\t100\n臺\ta\t1\n臺\td\t1\n".into()).unwrap(),
        }
    }

    #[test]
    fn original_word_frequency_precedes_simplified_probability() {
        let s = fixture();
        let mut t = Counts::default();
        assert_eq!(s.best("臺", &["b".into(), "a".into()], &mut t), 1);
        assert_eq!(s.best("臺", &["d".into(), "a".into()], &mut t), 0);
        assert_eq!(
            s.best("臺", &["x".into(), "c".into(), "b".into()], &mut t),
            1
        );
        assert_eq!(s.best("臺", &["x".into(), "y".into()], &mut t), 0);
        assert_eq!((t.corpus, t.dictionary, t.first), (2, 1, 1));
    }

    #[test]
    fn first_exact_cardinal_or_initial_variant() {
        let s = fixture();
        let a = s
            .resolve(
                &serde_json::to_vec(&json!({"segments":[[
            [[0,3],null,[["digit_sequence","d"],["integer_cardinal_liang_variant","l"],
                ["integer_cardinal","k a"],["integer_cardinal","q"]]],
            [[3,6],null,[["digit_sequence","z"],["digit_sequence","s"]]]
        ]],"syllables":[]}))
                .unwrap(),
            )
            .unwrap();
        let w = &a.segments[0];
        assert_eq!(w[0].phones, ["k", "a"]);
        assert_eq!(w[0].n_candidates, 4);
        assert_eq!(w[1].phones, ["z"]);
        assert!(w[1].word.is_none());
        let counts = a.selection.unwrap();
        assert_eq!((counts.cardinal, counts.digits), (1, 1));
    }

    #[test]
    fn reject_forged_or_missing_candidates() {
        let s = fixture();
        for alias in [
            json!([[0, 1], "臺", 1]),
            json!([[0, 1], "臺", ["a"]]),
            json!([[0, 1], "台", 2]),
            json!([[0, 1], null, ["a"]]),
            json!([[0, 1], "字", []]),
            json!([[0, 1], "字", ["x  y"]]),
            json!([[0, 1], null, [["bad", "x"]]]),
            json!([[0, 1], null, [["digit_sequence", "en_AA"]]]),
        ] {
            let packet = json!({"segments":[[alias]],"syllables":[]});
            assert!(s.resolve(&serde_json::to_vec(&packet).unwrap()).is_err());
        }
    }

    #[test]
    fn exact_keys_and_ordered_rows() {
        let c = Corpus::new("人\ta\t1\n人\ta n\t2\n人人\ta\t3\n".into()).unwrap();
        assert_eq!(c.count("人", "a"), Some(1));
        assert_eq!(c.count("人", "a n"), Some(2));
        assert_eq!(c.count("人人", "a"), Some(3));
        assert_eq!(c.count("人", "a n n"), None);
        for bad in [
            "",
            "a\tp\t0\n",
            "a\tb\t1",
            "b\tx\t1\na\tx\t1\n",
            "a\tb\t1\na\tb\t2\n",
        ] {
            assert!(Corpus::new(bad.into()).is_err());
        }
    }

    fn root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local")
    }

    fn probes() -> std::path::PathBuf {
        std::env::var_os("OPENFORMOSA_READING_PROBES")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root().join("magpie-reading"))
    }

    #[test]
    #[ignore = "requires the authorized V2 tables and check_magpie_reading.py captures"]
    fn release_choices() -> Result<()> {
        let s = Selector::load(&root().join("magpie-v2-reading"))?;
        let path = probes().join("choices.jsonl");
        let mut counts = Counts::default();
        let (mut lexicon, mut corpus, mut variants, mut corpus_rows) = (0, 0, 0, 0);
        let mut changed = (0, 0);
        for line in BufReader::new(fs::File::open(path)?).lines() {
            let (group, word, p, i): (String, String, Vec<String>, usize) =
                serde_json::from_str(&line?)?;
            if group == "lexicon" {
                lexicon += 1;
                variants += p.len();
                assert_eq!(
                    s.lex.words.get(&word),
                    Some(&p),
                    "dictionary order at {lexicon}"
                );
                changed.0 += usize::from(i != 0);
            } else {
                assert_eq!(group, "corpus");
                corpus += 1;
                corpus_rows += p.len();
                assert!(p.iter().all(|ph| s.corpus.count(&word, ph).is_some()));
                changed.1 += usize::from(i != 0);
            }
            assert_eq!(
                s.best(&word, &p, &mut counts),
                i,
                "{group} row {}",
                lexicon + corpus
            );
        }
        assert_eq!(
            (lexicon, variants, corpus, corpus_rows),
            (20890, 28483, 330750, 397505)
        );
        assert_eq!(changed, (3034, 26323));
        eprintln!(
            "release lexicon={lexicon} corpus={corpus} nonfirst={changed:?} {}",
            json!(counts)
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires check_magpie_reading.py aliases"]
    fn release_aliases() -> Result<()> {
        let s = Selector::load(&root().join("magpie-v2-reading"))?;
        let path = probes().join("aliases.jsonl");
        let (mut segments, mut ordinary, mut integers) = (0, 0, 0);
        for line in BufReader::new(fs::File::open(path)?).lines() {
            let r: Value = serde_json::from_str(&line?)?;
            let packet = json!({"segments":[r["packed"]],"syllables":[]});
            let a = s.resolve(&serde_json::to_vec(&packet)?)?;
            let q = super::super::Mandarin {
                segments: vec![r["segment"].as_str().unwrap().into()],
                syllables: vec![],
            };
            a.validate(&q)?;
            let aliases = r["aliases"].as_array().unwrap();
            assert_eq!(a.segments[0].len(), aliases.len());
            for (k, (entry, alias)) in a.segments[0].iter().zip(aliases).enumerate() {
                assert_eq!(json!(entry.span), alias[0]);
                assert_eq!(json!(entry.word), alias[1]["normalized_word"]);
                assert_eq!(
                    entry.n_candidates,
                    alias[1]["candidates"].as_array().unwrap().len()
                );
                assert_eq!(json!(entry.phones), r["expected"][k]);
                if entry.word.is_some() {
                    ordinary += 1;
                } else {
                    integers += 1;
                }
            }
            segments += 1;
        }
        assert_eq!((segments, ordinary, integers), (171, 233, 55));
        eprintln!("release aliases={segments} words={ordinary} integers={integers}");
        Ok(())
    }
}
