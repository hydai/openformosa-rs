//! D58. Read an integer verbalization or one lower-case pinyin token without MFA.
//! OOV text conversion, literal-space segmentation and word caching belong to the host.
use crate::{
    Alphabet, MAX_BYTES, MAX_PINYIN_BYTES, integer_pinyin,
    paths::{Phones, Pronunciation, write_records},
    rule::Rule,
};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

pub const ACOUSTIC_BYTES: usize = 12367;
const ACOUSTIC_SHA: [u8; 32] = [
    0xb6, 0xe0, 0x92, 0x13, 0x82, 0x8c, 0xd5, 0xa0, 0xf4, 0x3f, 0xb0, 0xfc, 0xe1, 0xdf, 0xc6, 0x37,
    0xa4, 0xcf, 0x71, 0x61, 0xef, 0x31, 0x86, 0x47, 0x5c, 0x46, 0x56, 0x5a, 0xd4, 0xd0, 0x07, 0xd6,
];

pub struct Inventory(pub(crate) HashSet<String>);

impl Inventory {
    pub fn load(raw: &[u8]) -> Result<Self> {
        ensure!(
            raw.len() == ACOUSTIC_BYTES && Sha256::digest(raw).as_slice() == ACOUSTIC_SHA,
            "unexpected Mandarin acoustic metadata"
        );
        let data: serde_json::Value = serde_json::from_slice(raw)?;
        let phones = data["phones"]
            .as_array()
            .context("missing acoustic phones")?;
        let allowed = phones
            .iter()
            .map(|p| {
                p.as_str()
                    .map(str::to_owned)
                    .context("invalid acoustic phone")
            })
            .collect::<Result<HashSet<_>>>()?;
        ensure!(
            allowed.len() == 142 && !allowed.contains(""),
            "wrong acoustic phone inventory"
        );
        Ok(Self(allowed))
    }

    fn finish(&self, paths: &mut Vec<Pronunciation>) -> Result<()> {
        // The release discards empty hypotheses before expanding sequence separators.
        paths.retain(|p| !p.text.is_empty());
        ensure!(!paths.is_empty(), ReadError::NoPronunciation);
        for p in paths {
            if p.text.contains('|') {
                p.text = p.text.replace('|', " ");
            }
            let mut tokens = p.text.split_whitespace().peekable();
            ensure!(
                tokens.peek().is_some() && tokens.all(|word| self.0.contains(word)),
                ReadError::OutsideInventory
            );
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ReadError {
    Uncovered,
    NoPronunciation,
    OutsideInventory,
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Uncovered => "G2P_uncovered_graphemes",
            Self::NoPronunciation => "G2P_no_pronunciation",
            Self::OutsideInventory => "G2P_phone_outside_acoustic_inventory",
        })
    }
}
impl std::error::Error for ReadError {}

pub enum Input<'a> {
    Integer(&'a str),
    Pinyin(&'a str),
}

pub struct Reader<'a> {
    pub alphabet: &'a Alphabet,
    pub phones: &'a Phones,
    pub rule: Rule<'a>,
    pub inventory: &'a Inventory,
}

fn covered(alphabet: &Alphabet, text: &str) -> bool {
    // Python str.isspace() also accepts these four control characters.
    !text.is_empty()
        && text.chars().all(|c| {
            alphabet.id(c).is_some()
                || (c != ' ' && (c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')))
        })
}

impl Reader<'_> {
    pub fn read(&self, input: Input<'_>) -> Result<Vec<Pronunciation>> {
        let mut bytes = [0; MAX_PINYIN_BYTES];
        let spelling = match input {
            Input::Integer(word) => {
                let n = integer_pinyin(word, &mut bytes)?;
                std::str::from_utf8(&bytes[..n])?
            }
            Input::Pinyin(text) => text,
        };
        let mut paths = self.search(spelling)?;
        self.inventory.finish(&mut paths)?;
        Ok(paths)
    }

    /// Explicit syllables use the first nonempty hypothesis and validate the
    /// inventory only after replacing its tone. D58 must still check both.
    pub(crate) fn search(&self, spelling: &str) -> Result<Vec<Pronunciation>> {
        ensure!(
            spelling.len() <= MAX_BYTES && covered(self.alphabet, spelling),
            ReadError::Uncovered
        );
        let word = self.alphabet.graph(spelling)?;
        ensure!(!word.steps().is_empty(), ReadError::NoPronunciation);
        let projected = self.rule.project(&word)?;
        ensure!(projected.byte_len() != 0, ReadError::NoPronunciation);
        let best = projected.remove_epsilon()?.two_unique()?;
        let mut raw = vec![0; best.byte_len()];
        best.write(&mut raw)?;
        self.phones.decode(&raw)
    }

    pub fn write_or_size(&self, input: Input<'_>, out: &mut [u8]) -> Result<usize> {
        write_records(&self.read(input)?, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_unpinned_inventory() {
        assert!(Inventory::load(b"{}").is_err());
        assert!(Inventory::load(&[0; ACOUSTIC_BYTES]).is_err());
    }

    #[test]
    fn check_before_lossy_graph_filter() {
        let table = Alphabet::index(&["a", "è", "'"], 3).unwrap();
        for text in ["a", "a'è", "a\tè", "a\u{1c}è", "a\u{3000}è"] {
            assert!(covered(&table, text), "{text:?}");
        }
        for text in ["", "A", "a è", "a\0è", "a|è", "a\u{300}", "a中"] {
            assert!(!covered(&table, text), "{text:?}");
        }
    }

    fn row(text: &str) -> Pronunciation {
        Pronunciation {
            text: text.into(),
            score: 0.25,
        }
    }

    #[test]
    fn filter_before_separators_and_check_every_candidate() {
        let table = Inventory(["a".to_owned(), "ʂ".to_owned()].into());
        let mut paths = vec![row(""), row("a|ʂ")];
        table.finish(&mut paths).unwrap();
        assert_eq!(paths, [row("a ʂ")]);
        for invalid in ["|", "x", "ʂ|a x"] {
            let err = table.finish(&mut vec![row("a"), row(invalid)]).unwrap_err();
            assert_eq!(
                err.downcast_ref::<ReadError>(),
                Some(&ReadError::OutsideInventory)
            );
        }
        let err = table.finish(&mut vec![row("")]).unwrap_err();
        assert_eq!(
            err.downcast_ref::<ReadError>(),
            Some(&ReadError::NoPronunciation)
        );
    }
}
