//! English word readings and compound boundaries for the pinned V2 release.
//! The local export contains pronunciations and frequencies, not precomputed cuts.
use super::{
    Table,
    g2p::{G2p, Prediction},
};
use crate::{bluemagpie_v2::split::MAX_BYTES, sha256};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, path::Path};

type Phones = Vec<u8>;
type Lexical = (Option<Phones>, &'static str);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lexicon {
    phones: Vec<String>,
    spell: Table<Phones>,
    prefix: Table<Phones>,
    dict: Table<Phones>,
    common: Table<u32>,
    extra: Table<Phones>,
    voted: Table<Phones>,
    table: Table<Vec<Phones>>,
}

pub struct English {
    lex: Lexicon,
    net: G2p,
}

struct Reading {
    alts: Vec<Phones>,
    how: &'static str,
    prediction: Option<Prediction>,
    lookup: &'static str,
}

impl Reading {
    fn direct(p: Phones, how: &'static str) -> Self {
        Self {
            alts: vec![p],
            how,
            prediction: None,
            lookup: "none",
        }
    }
}

// Python's [A-Z]+(?![a-z])|[A-Z]?[a-z]+, including the greedy acronym
// before a capitalized word. Apostrophes separate matches.
fn camel(word: &str) -> Vec<&str> {
    let b = word.as_bytes();
    let mut parts = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let start = i;
        if !b[i].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        while i < b.len() && b[i].is_ascii_uppercase() {
            i += 1;
        }
        if i > start + 1 && i < b.len() && b[i].is_ascii_lowercase() {
            i -= 1;
        } else {
            while i < b.len() && b[i].is_ascii_lowercase() {
                i += 1;
            }
        }
        parts.push(&word[start..i]);
    }
    parts
}

fn unstress(p: &[u8]) -> Phones {
    // The exported vocabulary ends in the 15 vowels followed by their stressed forms.
    p.iter()
        .map(|&x| if x >= 42 { x - 15 } else { x })
        .collect()
}

fn distance(a: &[u8], b: &[u8]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let next = (prev + usize::from(x != y))
                .min(row[j] + 1)
                .min(row[j + 1] + 1);
            prev = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

impl Lexicon {
    fn names(&self, p: &[u8]) -> Vec<&str> {
        p.iter()
            .map(|&x| self.phones[x as usize].as_str())
            .collect()
    }

    fn spell(&self, word: &str) -> Phones {
        word.to_ascii_uppercase()
            .chars()
            .filter_map(|c| self.spell.get(&c.to_string()))
            .flatten()
            .copied()
            .collect()
    }

    fn suffix(&self, w: &str) -> Option<Phones> {
        for ending in ["'s", "ers", "es", "s", "ing", "ed", "er", "ly"] {
            let Some(stem) = w.strip_suffix(ending) else {
                continue;
            };
            let restore = matches!(ending, "ing" | "ed" | "er" | "ers");
            for base in [Some(stem.into()), restore.then(|| format!("{stem}e"))]
                .into_iter()
                .flatten()
            {
                if base.len() < 3 {
                    continue;
                }
                let Some(phones) = self.dict.get(&base) else {
                    continue;
                };
                let last = self.phones[*phones.last()? as usize].as_str();
                let quiet = matches!(last, "P" | "T" | "K" | "F" | "TH" | "S" | "SH" | "CH");
                let tail: &[&str] = match ending {
                    "'s" | "s" | "es" if matches!(last, "S" | "Z" | "SH" | "ZH" | "CH" | "JH") => {
                        &["IH", "Z"]
                    }
                    "'s" | "s" | "es" if quiet => &["S"],
                    "'s" | "s" | "es" => &["Z"],
                    "ers" => &["ER", "Z"],
                    "ing" => &["IH", "NG"],
                    "ed" if matches!(last, "T" | "D") => &["IH", "D"],
                    "ed" if quiet => &["T"],
                    "ed" => &["D"],
                    "er" => &["ER"],
                    _ => &["L", "IY"],
                };
                let mut result = phones.clone();
                for symbol in tail {
                    result.push(self.phones.iter().position(|s| s == symbol)? as u8);
                }
                return Some(result);
            }
        }
        None
    }

    // Minimize dictionary pieces. Descending cuts preserve the longest first
    // piece on a tie. Memoize suffix solutions to bound work on repeated letters.
    fn segment(&self, w: &str) -> Option<Phones> {
        let n = w.len();
        let mut best = vec![None::<(usize, Phones)>; n + 1];
        for start in (0..=n.checked_sub(6)?).rev() {
            for k in (start + 3..=n - 2).rev() {
                let Some(left) = self.dict.get(&w[start..k]) else {
                    continue;
                };
                let (count, tail) = if let Some(right) = self.dict.get(&w[k..]) {
                    (1, right)
                } else if let Some((c, p)) = &best[k] {
                    (*c, p)
                } else {
                    continue;
                };
                if best[start].as_ref().is_none_or(|(old, _)| *old > count + 1) {
                    best[start] = Some((count + 1, [left.as_slice(), tail.as_slice()].concat()));
                }
            }
        }
        best[0].take().map(|(_, p)| p)
    }

    fn stressed(&self, word: &str) -> Lexical {
        let lower = word.to_ascii_lowercase();
        let w = lower.trim_matches('\'');
        if w.is_empty() {
            return (None, "unknown");
        }
        if !word.bytes().any(|c| c.is_ascii_lowercase())
            && (w.len() <= 3 || !self.dict.contains_key(w))
        {
            return (Some(self.spell(w)), "letters");
        }
        if let Some(p) = self.dict.get(w) {
            return (Some(p.clone()), "dict");
        }
        if let Some(p) = self.suffix(w) {
            return (Some(p), "suffix");
        }
        let parts = camel(word);
        if parts.len() > 1
            && let Some(all) = parts
                .iter()
                .map(|s| self.stressed(s).0)
                .collect::<Option<Vec<_>>>()
        {
            return (Some(all.concat()), "camel");
        }
        if let Some(p) = self.segment(w) {
            return (Some(p), "compound");
        }
        (None, "unknown")
    }

    fn splits(&self, w: &str) -> Vec<(usize, Phones)> {
        let mut splits = Vec::new();
        for k in 2..w.len().saturating_sub(1) {
            let (x, y) = w.split_at(k);
            let Some(r) = self.dict.get(y) else {
                continue;
            };
            let left = if k >= 3 {
                self.dict.get(x)
            } else if y.len() >= 4 {
                self.prefix.get(x)
            } else {
                None
            };
            if let Some(l) = left {
                splits.push((k, [l.as_slice(), r.as_slice()].concat()));
            }
        }
        splits
    }

    fn frequency(&self, w: &str) -> u32 {
        if self.prefix.contains_key(w) {
            return 1_000_000;
        }
        if w.len() >= 3 && unstress(&self.dict[w]) != unstress(&self.spell(w)) {
            return self.common.get(w).copied().unwrap_or(0);
        }
        0
    }

    fn best_split(&self, w: &str, top: &[u8]) -> Option<(bool, Phones)> {
        let target = unstress(top);
        let mut choices = Vec::new();
        for (k, p) in self.splits(w) {
            let (x, y) = w.split_at(k);
            let count = if self.prefix.contains_key(x) {
                self.frequency(y).max(20)
            } else {
                self.frequency(x).min(self.frequency(y))
            };
            let d = distance(&unstress(&p), &target);
            if count >= 20 || d <= 1 {
                choices.push((count < 20, d, std::cmp::Reverse(count), p));
            }
        }
        // The last tie-break is the sequence of ARPAbet strings, not vocabulary IDs.
        choices
            .into_iter()
            .min_by(|a, b| {
                (a.0, a.1, a.2)
                    .cmp(&(b.0, b.1, b.2))
                    .then_with(|| self.names(&a.3).cmp(&self.names(&b.3)))
            })
            .map(|(rare, _, _, p)| (!rare, p))
    }
}

impl English {
    pub fn load(dir: &Path) -> Result<Self> {
        let pin: Value =
            serde_json::from_str(include_str!("../../../../references/bluemagpie-v2.json"))?;
        let export: Value = serde_json::from_str(include_str!(
            "../../../../references/bluemagpie-v2-english.json"
        ))?;
        let sources = export["sources"]
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("missing English sources"))?;
        ensure!(
            pin["revision"] == export["revision"]
                && pin["commit"] == export["commit"]
                && sources.len() == 7
                && sources.iter().all(|(k, v)| pin["files"][k]["sha256"] == *v),
            "incompatible English export"
        );
        let file = dir.join("lexicon.json");
        let spec = &export["lexicon"];
        ensure!(
            file.metadata()?.len() == spec["bytes"],
            "unexpected English lexicon length"
        );
        let data = fs::read(file)?;
        ensure!(
            sha256(&data) == spec["sha256"],
            "English lexicon SHA-256 mismatch"
        );
        let lex: Lexicon = serde_json::from_slice(&data)?;
        ensure!(
            lex.phones.len() == 57
                && lex.dict.len() == spec["counts"]["dict"]
                && lex.table.len() == spec["counts"]["table"],
            "invalid English lexicon"
        );
        Ok(Self {
            lex,
            net: G2p::load(dir, &export["model"])?,
        })
    }

    fn nbest(&mut self, w: &str) -> Result<Reading> {
        if let Some(v) = self.lex.table.get(w).filter(|v| !v.is_empty()) {
            return Ok(Reading {
                alts: v.clone(),
                how: "g2p",
                prediction: None,
                lookup: "table",
            });
        }
        if w.is_empty() {
            return Ok(Reading {
                alts: vec![],
                how: "unknown",
                prediction: None,
                lookup: "none",
            });
        }
        let p = self.net.predict(w)?;
        Ok(Reading {
            alts: p.candidates.iter().map(|(v, _)| v.clone()).collect(),
            how: "g2p",
            prediction: Some(p),
            lookup: "model",
        })
    }

    fn compound(&mut self, w: &str, ph: Phones) -> Result<Reading> {
        if let Some(extra) = self.lex.extra.get(w) {
            return Ok(Reading::direct(extra.clone(), "extra"));
        }
        let mut r = self.nbest(w)?;
        if r.alts.is_empty() {
            r.alts.push(ph);
            r.how = "compound";
            return Ok(r);
        }
        let split = self.lex.best_split(w, &r.alts[0]);
        if let Some((true, p)) = split {
            r.how = if ph == p { "compound" } else { "split" };
            r.alts = vec![p];
            return Ok(r);
        }
        if let Some((false, p)) = split {
            r.alts.insert(0, p);
        }
        if let Some(v) = self.lex.voted.get(w) {
            r.alts.insert(0, v.clone());
            r.how = "voted";
        } else if r.alts[0] == ph {
            r.how = "compound";
        }
        r.alts.push(ph.clone());
        let mut unique = Vec::new();
        for p in r.alts {
            if !unique.contains(&p) {
                unique.push(p);
            }
        }
        unique.truncate(5);
        if !unique.contains(&ph) {
            unique.truncate(4);
            unique.push(ph);
        }
        r.alts = unique;
        Ok(r)
    }

    fn alternatives(&mut self, w: &str, ph: Option<Phones>, how: &'static str) -> Result<Reading> {
        if let Some(p) = ph {
            return if how == "compound" {
                self.compound(w, p)
            } else {
                Ok(Reading::direct(p, how))
            };
        }
        if let Some(p) = self.lex.extra.get(w) {
            return Ok(Reading::direct(p.clone(), "extra"));
        }
        if w.len() >= 6
            && let Some((_, p)) = self
                .lex
                .splits(w)
                .into_iter()
                .find(|(k, _)| self.lex.prefix.contains_key(&w[..*k]))
        {
            return Ok(Reading::direct(p, "split"));
        }
        let mut r = self.nbest(w)?;
        if let Some(p) = self.lex.voted.get(w) {
            r.alts.retain(|x| x != p);
            r.alts.insert(0, p.clone());
            r.how = "voted";
        }
        if (1..=5).contains(&w.len()) {
            let spell = self.lex.spell(w);
            if !spell.is_empty() && !w.contains(['a', 'e', 'i', 'o', 'u', 'y']) && r.how != "voted"
            {
                r.alts.retain(|x| *x != spell);
                r.alts.insert(0, spell);
            } else if !spell.is_empty() && !r.alts.contains(&spell) {
                r.alts.push(spell);
            }
        }
        if r.alts.is_empty() {
            r.how = "unknown";
        }
        Ok(r)
    }

    fn lexical(&self, word: &str) -> Result<Lexical> {
        ensure!(
            (1..=128).contains(&word.len())
                && word.bytes().all(|x| x.is_ascii_alphabetic() || x == b'\''),
            "invalid English word"
        );
        Ok(self.lex.stressed(word))
    }

    // The first pass has no stress or G2P. The renderer can revise this
    // reading later in pronounce(), after any Tâi-lô splicing.
    pub(crate) fn frontend(&self, word: &str) -> Result<(Vec<String>, &'static str)> {
        let (phones, how) = match self.lexical(word)? {
            (Some(p), how) => (p, how),
            (None, _) => (self.lex.spell(word), "spelled"),
        };
        ensure!(!phones.is_empty(), "unreadable Latin token");
        let names = self
            .lex
            .names(&unstress(&phones))
            .into_iter()
            .map(|p| format!("en_{p}"))
            .collect();
        Ok((names, how))
    }

    fn lookup(&mut self, word: &str) -> Result<(Reading, Phones, &'static str)> {
        let (ph, lex) = self.lexical(word)?;
        let stress = ph.clone().unwrap_or_else(|| self.lex.spell(word));
        let w = word[..word.len().min(40)].to_ascii_lowercase();
        let r = self.alternatives(&w, ph, lex)?;
        Ok((r, stress, lex))
    }

    /// The renderer replaces the frontend pronunciation only for explicit
    /// alternatives or when removing lexical stress recovers the same phones.
    pub(crate) fn pronounce(
        &mut self,
        word: &str,
        phones: &mut Vec<String>,
    ) -> Result<&'static str> {
        let (r, stress, _) = self.lookup(word)?;
        let choice = if matches!(r.how, "extra" | "g2p" | "voted" | "split")
            && let Some(first) = r.alts.first()
        {
            first
        } else if !stress.is_empty()
            && self
                .lex
                .names(&unstress(&stress))
                .into_iter()
                .eq(phones.iter().map(|p| p.strip_prefix("en_").unwrap_or("")))
        {
            &stress
        } else {
            return Ok("frontend");
        };
        *phones = self
            .lex
            .names(choice)
            .into_iter()
            .map(|s| format!("en_{s}"))
            .collect();
        Ok(r.how)
    }

    /// One English token already isolated by the release frontend.
    pub fn read(&mut self, word: &str) -> Result<Value> {
        let (r, stress, lex) = self.lookup(word)?;
        let alts: Vec<_> = r.alts.iter().map(|p| self.lex.names(p)).collect();
        Ok(
            json!({"lex":lex,"how":r.how,"lookup":r.lookup,"model":r.prediction,
            "stress":self.lex.names(&stress),"alts":alts}),
        )
    }

    /// Replace only splits selected by Reader.split_at. Offsets refer to
    /// Unicode scalars in the normalized run before inserting any spaces.
    pub fn rewrite(&mut self, parts: &mut [String]) -> Result<Vec<Value>> {
        let mut trace = Vec::new();
        let mut remaining = MAX_BYTES;
        let mut models = 0;
        for (run, text) in parts.iter_mut().enumerate() {
            let mut result = String::new();
            let (mut cursor, mut pos) = (0, 0);
            for (start, word) in super::super::plain::candidates(text) {
                ensure!(trace.len() < 1024, "too many English candidates");
                result.push_str(&text[cursor..start]);
                pos += text[cursor..start].chars().count();
                let mut cut = None;
                let mut route = "none";
                let mut how = "long";
                let mut lex = "long";
                if word.len() <= 40 {
                    let (phones, kind) = self.lex.stressed(word);
                    lex = kind;
                    how = kind;
                    if let Some(p) = phones
                        && kind == "compound"
                    {
                        let w = word.to_ascii_lowercase();
                        if !self.lex.extra.contains_key(&w) && !self.lex.table.contains_key(&w) {
                            models += 1;
                            ensure!(models <= 64, "too many English model requests");
                        }
                        let r = self.compound(&w, p)?;
                        route = r.lookup;
                        how = r.how;
                        if r.how == "split" {
                            cut = self.lex.splits(&w).into_iter().find_map(|(k, p)| {
                                (p == r.alts[0]
                                    && !self.lex.prefix.contains_key(&w[..k])
                                    && w.len() - k >= 3)
                                    .then_some(k)
                            });
                        }
                    }
                }
                trace.push(json!({"run":run,"span":[pos,pos+word.len()],"lex":lex,"how":how,"lookup":route,"cut":cut}));
                if let Some(k) = cut {
                    result.push_str(&word[..k]);
                    result.push(' ');
                    result.push_str(&word[k..]);
                } else {
                    result.push_str(word);
                }
                cursor = start + word.len();
                pos += word.len();
            }
            result.push_str(&text[cursor..]);
            ensure!(result.len() <= remaining, "English output limit");
            remaining -= result.len();
            *text = result;
        }
        Ok(trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn acronym_boundaries() {
        assert_eq!(camel("HTTPServer"), ["HTTP", "Server"]);
        assert_eq!(camel("pretrain's"), ["pretrain", "s"]);
        assert_eq!(camel("PreTrain"), ["Pre", "Train"]);
        assert_eq!(camel("ABcABC"), ["A", "Bc", "ABC"]);
    }
    #[test]
    fn phone_edit_distance() {
        assert_eq!(distance(&[], &[2, 3, 4]), 3);
        assert_eq!(distance(&[2, 3, 4], &[2, 1, 3, 4]), 1);
        assert_eq!(distance(&[3, 4, 5], &[3, 2, 5]), 1);
        assert_eq!(unstress(&[4, 27, 42, 56]), [4, 27, 27, 41]);
    }
}
