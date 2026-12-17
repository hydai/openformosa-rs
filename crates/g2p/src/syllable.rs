//! Explicit Mandarin overrides. The release votes and frequent homophones
//! are fixed offline. Only missing bases need a first-tone G2P search.
use crate::{
    MAX_BYTES,
    paths::write_records,
    reader::{Inventory, ReadError, Reader},
};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

pub const TABLE_BYTES: usize = 65828;
const TABLE_SHA: [u8; 32] = [
    0x07, 0x2d, 0xb2, 0x87, 0x91, 0x57, 0xc7, 0xc6, 0x26, 0xd2, 0x7e, 0x1f, 0x2d, 0xdc, 0xed, 0xeb,
    0x06, 0xd0, 0x12, 0x6d, 0x23, 0x71, 0x11, 0x65, 0x62, 0x4c, 0x9c, 0x74, 0x77, 0xe2, 0x17, 0x80,
];
const MARKS: [&str; 4] = ["˥", "˧˥", "˨˩˦", "˥˩"];
const ZHUYIN: &str =
    "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦˊˇˋ˙";

pub struct Syllables {
    votes: HashMap<String, Vec<String>>,
    homophones: HashMap<String, char>,
    zhuyin: HashMap<String, String>,
    accents: HashMap<String, String>,
}

pub struct Reading {
    pub phones: Vec<String>,
    pub homophone: Option<char>,
    /// Size of the D53 records before tone replacement. Zero for a vote.
    pub search_bytes: usize,
}

#[derive(Debug)]
pub struct NeedTranscription;

impl std::fmt::Display for NeedTranscription {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("spelling outside the frozen transcription table")
    }
}
impl std::error::Error for NeedTranscription {}

fn split(numbered: &str) -> Result<(&str, usize)> {
    let tone = match numbered.as_bytes().last() {
        Some(b'1'..=b'4') => usize::from(numbered.as_bytes()[numbered.len() - 1] - b'0'),
        Some(b'6'..=b'9') | None => return Err(ReadError::Uncovered.into()),
        _ => 5,
    };
    let base = numbered.trim_end_matches(|c| matches!(c, '0'..='5'));
    ensure!(!base.is_empty(), ReadError::Uncovered);
    Ok((base, tone))
}

fn apply(phones: &mut [String], base: &str, tone: usize, inventory: &Inventory) -> Result<()> {
    let allowed = &inventory.0;
    let p = phones
        .iter_mut()
        .rev()
        .find(|p| MARKS.iter().any(|m| allowed.contains(&format!("{p}{m}"))))
        .ok_or(ReadError::NoPronunciation)?;
    if tone == 5 {
        let neutral = if p == "o" && base.ends_with('e') {
            "ə"
        } else {
            p.as_str()
        };
        *p = ["", "˩", "˧"]
            .map(|suffix| format!("{neutral}{suffix}"))
            .into_iter()
            .find(|c| allowed.contains(c))
            .unwrap_or_else(|| format!("{p}˥"));
    } else {
        p.push_str(MARKS[tone - 1]);
    }
    ensure!(
        phones.iter().all(|p| allowed.contains(p)),
        ReadError::OutsideInventory
    );
    Ok(())
}

impl Syllables {
    pub fn load(raw: &[u8]) -> Result<Self> {
        ensure!(
            raw.len() == TABLE_BYTES && Sha256::digest(raw).as_slice() == TABLE_SHA,
            "unexpected Mandarin syllable tables"
        );
        let mut data: serde_json::Value = serde_json::from_slice(raw)?;
        let tables = Self {
            votes: serde_json::from_value(data["votes"].take())?,
            homophones: serde_json::from_value(data["homophones"].take())?,
            zhuyin: serde_json::from_value(data["zhuyin"].take())?,
            accents: serde_json::from_value(data["accents"].take())?,
        };
        ensure!(
            (
                tables.votes.len(),
                tables.homophones.len(),
                tables.zhuyin.len(),
                tables.accents.len()
            ) == (402, 926, 2080, 31),
            "wrong Mandarin tables"
        );
        Ok(tables)
    }

    /// Look up a single matched Zhuyin unit inside a joined spelling.
    pub fn numbered(&self, unit: &str) -> Option<&str> {
        self.zhuyin.get(unit).map(String::as_str)
    }

    pub fn read(&self, token: &str, reader: &Reader<'_>) -> Result<Reading> {
        ensure!(
            !token.is_empty() && token.len() <= MAX_BYTES,
            ReadError::Uncovered
        );
        let numbered = if token.chars().all(|c| ZHUYIN.contains(c)) {
            self.zhuyin.get(token).ok_or(NeedTranscription)?.clone()
        } else {
            token.replace('v', "ü").replace("u:", "ü")
        };
        let (base, _) = split(&numbered)?;
        self.resolve(
            &numbered,
            self.accents.get(base).map(String::as_str),
            reader,
        )
    }

    /// Unusual joined spellings may need the host's Dragonmapper transcriber.
    /// A transcript cannot bypass voting, grapheme checks or tone validation.
    pub fn resolve(
        &self,
        numbered: &str,
        accent: Option<&str>,
        reader: &Reader<'_>,
    ) -> Result<Reading> {
        let (base, tone) = split(numbered)?;
        let (mut phones, search_bytes) = if let Some(voted) = self.votes.get(base) {
            (voted.clone(), 0)
        } else {
            let text = accent.ok_or(NeedTranscription)?;
            ensure!(
                text.chars().all(|c| reader.alphabet.id(c).is_some()),
                ReadError::Uncovered
            );
            let paths = reader.search(text)?;
            let best = paths
                .iter()
                .find(|p| !p.text.is_empty())
                .ok_or(ReadError::NoPronunciation)?;
            let phones = best
                .text
                .split(|c: char| c == '|' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .map(|s| s.replace(['˥', '˦', '˧', '˨', '˩'], ""))
                .collect();
            (phones, write_records(&paths, &mut [])?)
        };
        apply(&mut phones, base, tone, reader.inventory)?;
        let homophone = self.homophones.get(&phones.join(" ")).copied();
        Ok(Reading {
            phones,
            homophone,
            search_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn inventory(items: &[&str]) -> Inventory {
        Inventory(items.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn pinned_tables_only() {
        assert!(Syllables::load(b"{}").is_err());
        assert!(Syllables::load(&vec![0; TABLE_BYTES]).is_err());
    }

    #[test]
    fn neutral_and_numeric_suffixes() {
        for token in ["de", "de5", "de0"] {
            assert_eq!(split(token).unwrap(), ("de", 5));
        }
        assert_eq!(split("ni1a3").unwrap(), ("ni1a", 3));
        for bad in ["", "2", "de9"] {
            assert!(split(bad).is_err());
        }
    }

    #[test]
    fn last_nucleus_and_every_phone() {
        let inv = inventory(&["a", "a˥", "b˨˩˦", "c"]);
        let mut p = ["a".into(), "b".into(), "c".into()];
        apply(&mut p, "test", 3, &inv).unwrap();
        assert_eq!(p, ["a", "b˨˩˦", "c"]);
        for bad in [
            &mut ["c".into(), "c".into()],
            &mut ["x".into(), "a".into()],
            &mut ["c".into(), "b".into()],
        ] {
            assert!(apply(bad, "test", 1, &inv).is_err());
        }
    }

    #[test]
    fn neutral_e_and_preference_order() {
        for (base, allowed, expected) in [
            ("de", vec!["o˥", "o", "ə˩", "ə˧", "ə"], "ə"),
            ("de", vec!["o˥", "o", "ə˩", "ə˧"], "ə˩"),
            ("de", vec!["o˥", "ə˧"], "ə˧"),
            ("de", vec!["o˥", "o"], "o˥"),
            ("do", vec!["o˥", "o", "ə"], "o"),
        ] {
            let mut p = ["o".into()];
            apply(&mut p, base, 5, &inventory(&allowed)).unwrap();
            assert_eq!(p[0], expected);
        }
    }
}
