//! Sparse PKU feature templates, in the accumulation order of the two models.
//! The caller verifies the pinned file digest before borrowing it for lookup.

use crate::{MAX_NODES, Model};
use anyhow::{Result, ensure};

const NUMBERS: &str = "0123456789.几二三四五六七八九十千万亿兆零１２３４５６７８９０％";
const PUNCT: &str = "-._,|/*:";

fn number(c: char) -> bool {
    NUMBERS.contains(c)
}

fn letter(c: char) -> bool {
    // The release omits full-width lowercase j. ASCII letters stay unchanged.
    matches!(c, 'Ａ'..='Ｚ' | 'ａ'..='ｉ' | 'ｋ'..='ｚ' | '／' | '・' | '－')
}

fn normalize(model: Model, renamed: &str) -> Vec<&str> {
    match model {
        Model::Segmentation => renamed
            .char_indices()
            .map(|(i, c)| {
                if number(c) {
                    "**Num"
                } else if letter(c) {
                    "**Letter"
                } else {
                    &renamed[i..i + c.len_utf8()]
                }
            })
            .collect(),
        Model::Pos => renamed
            .split(' ')
            .map(|s| if s.chars().all(number) { "**Num" } else { s })
            .collect(),
    }
}

fn hash(s: &[u8]) -> usize {
    s.iter().fold(2166136261u32, |h, &b| {
        (h ^ u32::from(b)).wrapping_mul(16777619)
    }) as usize
}

fn at(bytes: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(4 * i..4 * i + 4)?.try_into().ok()?,
    ))
}

pub(crate) struct Index<'a> {
    slots: &'a [u8],
    offsets: &'a [u8],
    keys: &'a [u8],
}

impl<'a> Index<'a> {
    pub(crate) fn read(data: &mut &'a [u8], count: usize) -> Result<Self> {
        let cap = (count * 2).next_power_of_two();
        ensure!(
            at(data, 0) == Some(count as u32) && at(data, 1) == Some(cap as u32),
            "PKU index shape"
        );
        let n = at(data, 2).ok_or_else(|| anyhow::anyhow!("short PKU index header"))? as usize;
        let start = 12 + cap * 4;
        let end = start + (count + 1) * 4;
        ensure!(
            data.len() >= end && n <= data.len() - end,
            "short PKU index"
        );
        let index = Self {
            slots: &data[12..start],
            offsets: &data[start..end],
            keys: &data[end..end + n],
        };
        ensure!(
            at(index.offsets, 0) == Some(0) && at(index.offsets, count) == Some(n as u32),
            "PKU index offsets"
        );
        *data = &data[end + n..];
        Ok(index)
    }

    pub(crate) fn lookup(&self, key: &str) -> Option<u32> {
        let mask = self.slots.len() / 4 - 1;
        let mut slot = hash(key.as_bytes()) & mask;
        // Verified during export. A collision is never a feature match.
        for _ in 0..128 {
            let id = at(self.slots, slot)?.checked_sub(1)?;
            let i = id as usize;
            let a = at(self.offsets, i)? as usize;
            let b = at(self.offsets, i + 1)? as usize;
            if self.keys.get(a..b)? == key.as_bytes() {
                return Some(id);
            }
            slot = (slot + 1) & mask;
        }
        None
    }
}

#[derive(Debug)]
pub struct Rows {
    pub offsets: Vec<u32>,
    pub ids: Vec<u32>,
    /// Optional diagnostic data. Each normalized node is prefixed by its LE byte length.
    pub normalized: Vec<u8>,
}

struct Builder<'a> {
    table: Index<'a>,
    scratch: String,
    rows: Rows,
}

impl Builder<'_> {
    fn start(&mut self) {
        self.rows.offsets.push(self.rows.ids.len() as u32);
        self.rows.ids.push(0);
    }

    fn add(&mut self, parts: &[&str]) {
        self.scratch.clear();
        for part in parts {
            self.scratch.push_str(part);
        }
        if let Some(id) = self.table.lookup(&self.scratch) {
            self.rows.ids.push(id);
        }
    }

    fn pos(&mut self, words: &[&str]) {
        const PRE: [&str; 3] = ["tr1.pre.1.", "tr1.pre.2.", "tr1.pre.3."];
        const POST: [&str; 3] = ["tr1.post.1.", "tr1.post.2.", "tr1.post.3."];
        for (i, &w) in words.iter().enumerate() {
            self.start();
            self.add(&["w.", w]);
            for (j, ((a, c), (b, _))) in w
                .char_indices()
                .zip(w.char_indices().rev())
                .take(3)
                .enumerate()
            {
                self.add(&[PRE[j], &w[..a + c.len_utf8()]]);
                self.add(&[POST[j], &w[b..]]);
            }
            let before = |k| i.checked_sub(k).map_or("BOS", |p| words[p]);
            let after = |k: usize| words.get(i + k).copied().unwrap_or("EOS");
            self.add(&["tr1.w-1.", before(1)]);
            self.add(&["tr1.w1.", after(1)]);
            self.add(&["tr1.w-2.", before(2)]);
            self.add(&["tr1.w2.", after(2)]);
            if i == 0 {
                self.add(&["tr1.w_-1_0.BOS"])
            } else {
                self.add(&["tr1.w_-1_0.", words[i - 1], ".", w])
            }
            if i + 1 == words.len() {
                self.add(&["tr1.w_0_1.EOS"])
            } else {
                self.add(&["tr1.w_0_1.", w, ".", words[i + 1]])
            }
        }
    }

    fn cut(&mut self, nodes: &[&str], vocab: Index<'_>) {
        // Word windows count normalized nodes, not UTF-8 bytes or the characters in **Num.
        let mut text = String::new();
        let mut ends = Vec::with_capacity(nodes.len() + 1);
        ends.push(0);
        for node in nodes {
            text.push_str(node);
            ends.push(text.len());
        }
        let words = |boundary: usize, left: bool| -> [Option<&str>; 5] {
            std::array::from_fn(|k| {
                let n = 6 - k;
                let (a, b) = if left {
                    (boundary.checked_sub(n)?, boundary)
                } else {
                    (boundary, boundary + n)
                };
                let key = &text[ends[a]..*ends.get(b)?];
                vocab.lookup(key).map(|_| key)
            })
        };
        let mut prev = [None; 5];
        let mut starts = words(0, false);
        for (i, &c) in nodes.iter().enumerate() {
            self.start();
            self.add(&["c.", c]);
            if i > 0 {
                self.add(&["c-1.", nodes[i - 1]]);
                self.add(&["c-1c.", nodes[i - 1], ".", c]);
            }
            if let Some(next) = nodes.get(i + 1) {
                self.add(&["c1.", next]);
                self.add(&["cc1.", c, ".", next]);
            }
            if i > 1 {
                self.add(&["c-2.", nodes[i - 2]]);
                self.add(&["c-2c-1.", nodes[i - 2], ".", nodes[i - 1]]);
            }
            if let Some(later) = nodes.get(i + 2) {
                self.add(&["c2.", later])
            }
            let stops = words(i + 1, true);
            let next = words(i + 1, false);
            for w in stops.into_iter().flatten() {
                self.add(&["w-1.", w])
            }
            for w in starts.into_iter().flatten() {
                self.add(&["w1.", w])
            }
            // The pinned table has no **noWord feature. Filter only absent windows.
            for (prefix, left, right) in [("ww.l.", prev, starts), ("ww.r.", stops, next)] {
                for l in left.into_iter().flatten() {
                    for r in right.into_iter().flatten() {
                        self.add(&[prefix, l, "*", r]);
                    }
                }
            }
            prev = stops;
            starts = next;
        }
    }
}

/// Input is a segmentation string or the nonempty words of a POS run separated
/// by one ASCII space. PKU splits at whitespace before either step.
pub fn extract(model: Model, table: &[u8], text: &str, count: usize, trace: bool) -> Result<Rows> {
    ensure!(
        (1..=MAX_NODES).contains(&count) && !text.is_empty() && text.len() <= MAX_NODES * 5,
        "PKU input bounds"
    );
    let mut data = table
        .strip_prefix(b"OFfeats1")
        .ok_or_else(|| anyhow::anyhow!("PKU feature format"))?;
    let cut = Index::read(&mut data, 937701)?;
    let pos = Index::read(&mut data, 166261)?;
    let vocab = Index::read(&mut data, 43100)?;
    ensure!(data.is_empty(), "trailing PKU data");
    if matches!(model, Model::Pos) {
        ensure!(text.split(' ').all(|s| !s.is_empty()), "empty PKU word");
    }
    let renamed = text.replace(|c: char| PUNCT.contains(c), "&");
    let nodes = normalize(model, &renamed);
    ensure!(nodes.len() == count, "PKU input length");
    let mut b = Builder {
        table: match model {
            Model::Segmentation => cut,
            Model::Pos => pos,
        },
        scratch: String::with_capacity(48),
        rows: Rows {
            ids: Vec::with_capacity(count * 9),
            offsets: Vec::with_capacity(count + 1),
            normalized: vec![],
        },
    };
    if trace {
        for node in &nodes {
            b.rows
                .normalized
                .extend_from_slice(&(node.len() as u32).to_le_bytes());
            b.rows.normalized.extend_from_slice(node.as_bytes());
        }
    }
    match model {
        Model::Segmentation => b.cut(&nodes, vocab),
        Model::Pos => b.pos(&nodes),
    }
    b.rows.offsets.push(b.rows.ids.len() as u32);
    Ok(b.rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(keys: &[&str]) -> Vec<u8> {
        let cap = (keys.len() * 2).next_power_of_two();
        let mut slots = vec![0u32; cap];
        let mut offsets = vec![0u32];
        let mut strings = Vec::new();
        for (i, key) in keys.iter().enumerate() {
            let mut p = hash(key.as_bytes()) & (cap - 1);
            while slots[p] != 0 {
                p = (p + 1) & (cap - 1);
            }
            slots[p] = i as u32 + 1;
            strings.extend_from_slice(key.as_bytes());
            offsets.push(strings.len() as u32);
        }
        let mut bytes: Vec<u8> = [keys.len() as u32, cap as u32, strings.len() as u32]
            .into_iter()
            .chain(slots)
            .chain(offsets)
            .flat_map(u32::to_le_bytes)
            .collect();
        bytes.extend(strings);
        bytes
    }

    fn builder(data: &[u8], count: usize) -> Result<Builder<'_>> {
        Ok(Builder {
            table: Index::read(&mut &data[..], count)?,
            scratch: String::new(),
            rows: Rows {
                offsets: vec![],
                ids: vec![],
                normalized: vec![],
            },
        })
    }

    #[test]
    fn release_normalization_distinguishes_characters_and_words() {
        let s = "一二几Ａｊｋｉ／・－Aa0.％𠀀".replace(|c: char| PUNCT.contains(c), "&");
        assert_eq!(
            normalize(Model::Segmentation, &s),
            [
                "一", "**Num", "**Num", "**Letter", "ｊ", "**Letter", "**Letter", "**Letter",
                "**Letter", "**Letter", "A", "a", "**Num", "&", "**Num", "𠀀"
            ]
        );
        let s = "一二 十二 ２％ 2.5 Ａ / 几".replace(|c: char| PUNCT.contains(c), "&");
        assert_eq!(
            normalize(Model::Pos, &s),
            ["一二", "**Num", "**Num", "2&5", "Ａ", "&", "**Num"]
        );
    }

    #[test]
    fn overlapping_word_windows_follow_length_and_pair_order() -> Result<()> {
        let keys = [
            "$$",
            "w-1.北京",
            "w-1.在北京",
            "w1.大学",
            "ww.l.北京*大学",
            "ww.r.北京*大学",
            "ww.l.在北京*大学",
            "ww.r.在北京*大学",
        ];
        let data = index(&keys);
        let vocab = index(&["北京", "在北京", "大学"]);
        let mut b = builder(&data, keys.len())?;
        b.cut(
            &["在", "北", "京", "大", "学"],
            Index::read(&mut &vocab[..], 3)?,
        );
        assert_eq!(b.rows.offsets, [0, 1, 2, 7, 11]);
        assert_eq!(b.rows.ids, [0, 0, 0, 2, 1, 7, 5, 0, 3, 6, 4, 0]);
        Ok(())
    }

    #[test]
    fn segmentation_counts_one_unit_per_marker_and_keeps_empty_context() -> Result<()> {
        let keys = [
            "$$",
            "c.**Num",
            "w1.**Num月",
            "w-1.**Num月",
            "c-1c.**Num.月",
            "c-2.**Num",
        ];
        let data = index(&keys);
        let vocab = index(&["**Num月"]);
        let mut b = builder(&data, keys.len())?;
        b.cut(
            &["**Num", "月", "甲", "乙"],
            Index::read(&mut &vocab[..], 1)?,
        );
        assert_eq!(b.rows.ids, [0, 1, 2, 0, 4, 3, 0, 5, 0]);
        Ok(())
    }

    #[test]
    fn pos_affixes_use_scalars_and_near_and_far_boundaries() -> Result<()> {
        let keys = [
            "$$",
            "tr1.pre.2.𠀀乙",
            "tr1.post.1.丙",
            "tr1.w-1.BOS",
            "tr1.w2.EOS",
            "tr1.w_-1_0.BOS",
            "tr1.w_0_1.𠀀乙丙.丁",
            "tr1.w_-1_0.𠀀乙丙.丁",
            "tr1.w_0_1.EOS",
        ];
        let data = index(&keys);
        let mut b = builder(&data, keys.len())?;
        b.pos(&["𠀀乙丙", "丁"]);
        assert_eq!(b.rows.ids, [0, 2, 1, 3, 4, 5, 6, 0, 4, 7, 8]);
        Ok(())
    }

    #[test]
    fn probe_collision_requires_exact_key_and_bounded_header() -> Result<()> {
        assert_eq!(hash(b"a") & 3, hash(b"e") & 3);
        let data = index(&["a", "e"]);
        let table = Index::read(&mut &data[..], 2)?;
        assert_eq!(table.lookup("a"), Some(0));
        assert_eq!(table.lookup("e"), Some(1));
        assert_eq!(table.lookup("i"), None);
        for n in 0..data.len() {
            assert!(Index::read(&mut &data[..n], 2).is_err());
        }
        assert!(Index::read(&mut &data[..], 3).is_err());
        assert!(extract(Model::Segmentation, &data, "a", 1, false).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "needs local BlueMagpie V2 PKU feature export"]
    fn all_exported_keys_and_bounds() -> Result<()> {
        let folder = std::env::var_os("OPENFORMOSA_PKU_FEATURES")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../.local/magpie-v2-features")
            });
        let bytes = std::fs::read(folder.join("features.bin"))?;
        let mut data = &bytes[8..];
        for count in [937701, 166261, 43100] {
            let table = Index::read(&mut data, count)?;
            for i in 0..count {
                let a = at(table.offsets, i).unwrap() as usize;
                let b = at(table.offsets, i + 1).unwrap() as usize;
                let key = std::str::from_utf8(&table.keys[a..b])?;
                assert!(!key.is_empty());
                assert_eq!(table.lookup(key), Some(i as u32));
            }
            println!("verified {count} PKU keys");
        }
        assert!(data.is_empty());
        for (text, n) in [("", 0), ("甲", 2), ("甲  乙", 3), ("甲", MAX_NODES + 1)] {
            assert!(extract(Model::Pos, &bytes, text, n, true).is_err());
        }
        let input = "a".repeat(MAX_NODES);
        let rows = extract(Model::Segmentation, &bytes, &input, MAX_NODES, false)?;
        assert_eq!(rows.offsets.len(), MAX_NODES + 1);
        assert!(rows.normalized.is_empty());
        Ok(())
    }
}
