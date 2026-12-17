// Rust adaptation of the V2 MFA and OpenFst pronunciation pipeline. See THIRD_PARTY_NOTICES.md.
//! Input acceptor, presorted rules and scored output paths for V2 Mandarin G2P.
//! IDs come from the local grapheme symbol table. No symbols are redistributed.
pub mod compose;
mod integer;
pub mod paths;
pub mod reader;
pub mod rule;
pub mod syllable;
pub use integer::{MAX_INTEGER_BYTES, MAX_PINYIN_BYTES, integer_pinyin};

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

pub const SYMBOL_BYTES: usize = 5434;
pub const MAX_BYTES: usize = 1 << 20;
pub const MAX_GRAPH_BYTES: usize = 78 + MAX_BYTES * 44;
const SHA: [u8; 32] = [
    0x82, 0xdb, 0x02, 0x53, 0x9e, 0x5b, 0xaa, 0x71, 0x2e, 0x06, 0x5b, 0x1d, 0xca, 0x49, 0xec, 0x22,
    0x64, 0x58, 0xa1, 0x3e, 0x77, 0xe5, 0xc7, 0xe6, 0xcb, 0x7f, 0xd8, 0x14, 0x56, 0x1b, 0x66, 0xc3,
];
const N: usize = 50;
const SKIP: u8 = u8::MAX;

pub struct Alphabet {
    ids: [u8; 512],
    single: [u16; N],
    pair: [[u16; N]; N],
}

/// Each position has a one-character arc, optionally followed by a
/// two-character arc. The final state has no arcs and is implicit.
#[derive(Debug, PartialEq, Eq)]
pub struct Graph {
    steps: Vec<[u16; 2]>,
    pairs: usize,
    sorted: bool,
}

impl Alphabet {
    pub fn load(table: &[u8]) -> Result<Self> {
        ensure!(
            table.len() == SYMBOL_BYTES && Sha256::digest(table).as_slice() == SHA,
            "unexpected Mandarin grapheme table"
        );
        let data = std::str::from_utf8(table)?;
        let mut entries = Vec::new();
        for (i, line) in data.lines().enumerate() {
            let (key, id) = line.split_once('\t').context("missing grapheme label")?;
            ensure!(id.parse::<usize>()? == i, "grapheme ID order");
            entries.push(key);
        }
        ensure!(
            entries.len() == 642 && entries[..3] == ["<eps>", "|", "_"],
            "grapheme table header"
        );
        Self::index(&entries[3..], N)
    }

    // The pinned alphabet consists of single scalars below U+0200. The
    // order of their numeric labels is unrelated to that of the pairs.
    fn index(keys: &[&str], expected: usize) -> Result<Self> {
        let mut table = Self {
            ids: [SKIP; 512],
            single: [0; N],
            pair: [[0; N]; N],
        };
        let mut count = 0;
        for (i, key) in keys.iter().enumerate() {
            let mut chars = key.chars();
            let first = chars.next().context("empty grapheme")?;
            if chars.next().is_none() {
                let slot = table
                    .ids
                    .get_mut(first as usize)
                    .context("unsupported grapheme")?;
                ensure!(*slot == SKIP && count < N, "duplicate or excess grapheme");
                *slot = count as u8;
                table.single[count] = u16::try_from(i + 3)?;
                count += 1;
            }
        }
        ensure!(count == expected, "wrong grapheme count");
        for (i, key) in keys.iter().enumerate() {
            let mut chars = key.chars();
            let a = chars.next().context("missing grapheme")?;
            if let Some(sep) = chars.next() {
                let b = chars.next().context("missing second grapheme")?;
                ensure!(
                    sep == '|' && chars.next().is_none(),
                    "unexpected grapheme order"
                );
                let a = table.id(a).context("unknown first grapheme")?;
                let b = table.id(b).context("unknown second grapheme")?;
                ensure!(table.pair[a][b] == 0, "duplicate pair");
                table.pair[a][b] = u16::try_from(i + 3)?;
            }
        }
        Ok(table)
    }

    fn id(&self, c: char) -> Option<usize> {
        let id = *self.ids.get(c as usize)?;
        (id != SKIP).then_some(id as usize)
    }

    /// The caller supplies a lower-case pinyin token. The release filters
    /// before forming adjacent pairs. In particular, this is not NFC.
    pub fn graph(&self, word: &str) -> Result<Graph> {
        ensure!(word.len() <= MAX_BYTES, "G2P input too long");
        let mut chars = word.chars().filter_map(|c| self.id(c)).peekable();
        let mut g = Graph {
            steps: Vec::with_capacity(word.len()),
            pairs: 0,
            sorted: true,
        };
        while let Some(a) = chars.next() {
            let single = self.single[a];
            let pair = chars.peek().map_or(0, |&b| self.pair[a][b]);
            if pair != 0 {
                g.pairs += 1;
                g.sorted &= single <= pair;
            }
            g.steps.push([single, pair]);
        }
        Ok(g)
    }
}

impl Graph {
    pub fn steps(&self) -> &[[u16; 2]] {
        &self.steps
    }

    pub fn byte_len(&self) -> usize {
        if self.steps.is_empty() {
            0
        } else {
            66 + 12 * (self.steps.len() + 1) + 16 * (self.steps.len() + self.pairs)
        }
    }

    /// Produce a symbol-free little-endian OpenFst vector, standard arcs,
    /// version 2. The host attaches the original symbol tables after reading.
    /// No start state is emitted for a completely filtered token.
    pub fn write(&self, out: &mut [u8]) -> Result<usize> {
        let n = self.byte_len();
        ensure!(out.len() >= n, "short G2P buffer");
        if n == 0 {
            return Ok(0);
        }
        let mut pos = 0;
        let mut put = |bytes: &[u8]| {
            out[pos..pos + bytes.len()].copy_from_slice(bytes);
            pos += bytes.len();
        };
        put(&0x7eb2fdd6u32.to_le_bytes());
        put(&6u32.to_le_bytes());
        put(b"vector");
        put(&8u32.to_le_bytes());
        put(b"standard");
        put(&2u32.to_le_bytes()); // version
        put(&0u32.to_le_bytes()); // no embedded symbol tables
        // Mutable, expanded, acyclic, unweighted, epsilon-free acceptor
        // in topological order. Both label orders follow the actual arcs.
        let properties = 0x006a_0a81_0003u64
            | if self.sorted {
                0x5000_0000
            } else {
                0xa000_0000
            };
        put(&properties.to_le_bytes());
        put(&0u64.to_le_bytes()); // start
        put(&((self.steps.len() + 1) as u64).to_le_bytes());
        put(&0u64.to_le_bytes()); // vector header leaves total arcs unset
        for (i, &[one, two]) in self.steps.iter().enumerate() {
            put(&f32::INFINITY.to_le_bytes());
            put(&(1u64 + u64::from(two != 0)).to_le_bytes());
            for (delta, id) in [(1, one), (2, two)] {
                if id == 0 {
                    continue;
                }
                let label = u32::from(id).to_le_bytes();
                put(&label);
                put(&label);
                put(&0f32.to_le_bytes());
                put(&((i + delta) as u32).to_le_bytes());
            }
        }
        put(&0f32.to_le_bytes()); // tropical One, accepting final state
        put(&0u64.to_le_bytes());
        debug_assert_eq!(pos, n);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alphabet() -> Alphabet {
        Alphabet::index(&["a", "a|b", "é|a", "b", "é"], 3).unwrap()
    }

    #[test]
    fn filter_before_joining_and_no_normalization() {
        let table = alphabet();
        assert_eq!(
            table.graph("a𠀀\0|béa").unwrap().steps(),
            [[3, 4], [6, 0], [7, 5], [3, 0]]
        );
        assert_eq!(table.graph("e\u{301}").unwrap().byte_len(), 0);
        assert_eq!(table.graph("é").unwrap().steps(), [[7, 0]]);
        assert_eq!(table.graph("").unwrap().byte_len(), 0);
    }

    #[test]
    fn preserve_overlapping_pairs_and_order() {
        let table = alphabet();
        let g = table.graph("éab").unwrap();
        assert_eq!(g.steps(), [[7, 5], [3, 4], [6, 0]]);
        assert!(!g.sorted);
        assert!(table.graph("ab").unwrap().sorted);
        let mut out = vec![0; g.byte_len()];
        assert_eq!(g.write(&mut out).unwrap(), 194);
        assert_eq!(&out[34..42], &0x006a_aa81_0003u64.to_le_bytes());
        assert_eq!(&out[50..58], &4u64.to_le_bytes());
        assert_eq!(&out[66..70], &f32::INFINITY.to_le_bytes());
        assert_eq!(
            &out[78..94],
            &[7, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
        );
        assert_eq!(
            &out[94..110],
            &[5, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]
        );
        assert_eq!(&out[182..], [0; 12]);
    }

    #[test]
    fn invalid_tables() {
        for keys in [
            &["a", "a"][..],
            &["a", "a|x"],
            &["a", "a|a", "a|a"],
            &["a", "a||a"],
            &[""],
            &["𠀀"],
        ] {
            assert!(Alphabet::index(keys, 1).is_err());
        }
        assert!(Alphabet::load(&[0; SYMBOL_BYTES]).is_err());
        assert!(Alphabet::load(b"").is_err());
    }

    #[test]
    fn reject_overflow_without_partial_writes() {
        let table = alphabet();
        assert!(table.graph(&"a".repeat(MAX_BYTES + 1)).is_err());
        let g = table.graph("ab").unwrap();
        let mut out = [42; 149];
        assert!(g.write(&mut out).is_err());
        assert_eq!(out, [42; 149]);
        assert_eq!(table.graph("a").unwrap().write(&mut out).unwrap(), 106);
        assert_eq!(&out[106..], [42; 43]);
    }
}
