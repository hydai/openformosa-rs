//! Complete segmentation and part-of-speech tagging for the pinned PKU models.
//! The default preprocessor has no entries. Only the postprocessor merges words.
use super::{
    MAX_NODES, Model,
    features::{self, Index},
};
use anyhow::{Context, Result, ensure};

pub struct Tokenizer {
    features: Vec<u8>,
    dictionary: Vec<u8>,
    cut: Vec<f64>,
    pos: Vec<f64>,
}

pub struct Tokens<'a> {
    pub pairs: Vec<(&'a str, &'static str)>,
    pub runs: usize,
    pub removed: usize,
}

const POS: [&str; 35] = [
    "a", "ad", "an", "b", "c", "d", "e", "f", "h", "i", "j", "k", "l", "m", "n", "nr", "ns", "nt",
    "nx", "nz", "o", "p", "q", "r", "s", "t", "u", "v", "vd", "vn", "vx", "w", "x", "y", "z",
];

fn dictionary(data: &[u8]) -> Result<Index<'_>> {
    let mut bytes = data
        .strip_prefix(b"OFwords1")
        .context("invalid PKU dictionary header")?;
    let index = Index::read(&mut bytes, 389925)?;
    ensure!(bytes.is_empty(), "trailing PKU dictionary bytes");
    Ok(index)
}

fn boundaries(text: &str, tags: &[u8]) -> Result<Vec<usize>> {
    let mut ends = Vec::new();
    let mut chars = text.char_indices();
    for &tag in tags {
        let (i, _) = chars.next().context("excess PKU segmentation labels")?;
        ensure!(tag < 5, "invalid PKU segmentation label");
        // B and B_single begin a new word. The initial character always starts one.
        if i != 0 && tag <= 1 {
            ends.push(i);
        }
    }
    ensure!(
        !text.is_empty() && chars.next().is_none(),
        "invalid PKU segmentation length"
    );
    ends.push(text.len());
    Ok(ends)
}

// One pass per width. The write cursor never passes the read cursor. A
// successful merge skips its entire window and cannot be retried at this
// width. A narrower pass can still include the result of a wider one.
fn merge(text: &str, ends: &mut Vec<usize>, contains: impl Fn(&str) -> bool) {
    for width in (2..=7).rev() {
        if ends.len() < width {
            continue;
        }
        let (mut i, mut out, mut start) = (0, 0, 0);
        while i < ends.len() {
            let mut take = 1;
            if let Some(&last) = ends.get(i + width - 1)
                && contains(&text[start..last])
            {
                let mut prev = start;
                let all_known = ends[i..i + width].iter().all(|&end| {
                    let known = contains(&text[prev..end]);
                    prev = end;
                    known
                });
                if !all_known {
                    take = width;
                }
            }
            i += take;
            start = ends[i - 1];
            ends[out] = start;
            out += 1;
        }
        ends.truncate(out);
    }
}

impl Tokenizer {
    /// The runtime validates each artifact's pinned length and SHA-256 before construction.
    pub fn from_verified(
        features: Vec<u8>,
        dict: Vec<u8>,
        cut: Vec<f64>,
        pos: Vec<f64>,
    ) -> Result<Self> {
        dictionary(&dict)?;
        ensure!(
            cut.len() == Model::Segmentation.weights() && pos.len() == Model::Pos.weights(),
            "PKU weight shape"
        );
        features::extract(Model::Segmentation, &features, "字", 1, false)?;
        Ok(Self {
            features,
            dictionary: dict,
            cut,
            pos,
        })
    }

    fn labels(&self, model: Model, text: &str, count: usize) -> Result<Vec<u8>> {
        let rows = features::extract(model, &self.features, text, count, false)?;
        let weights = match model {
            Model::Segmentation => &self.cut,
            Model::Pos => &self.pos,
        };
        Ok(model.decode(weights, &rows.offsets, &rows.ids)?.tags)
    }

    /// Return byte ends before dictionary merging, for diagnostics and the cut pipeline.
    pub fn segment(&self, run: &str) -> Result<Vec<usize>> {
        boundaries(
            run,
            &self.labels(Model::Segmentation, run, run.chars().count())?,
        )
    }

    /// Apply the fixed postprocessor to a partition of a single non-whitespace run.
    pub fn merge(&self, run: &str, ends: &mut Vec<usize>) -> Result<()> {
        ensure!(
            ends.first().is_some_and(|&x| x > 0)
                && ends.last() == Some(&run.len())
                && ends
                    .windows(2)
                    .all(|pair| pair[0] < pair[1] && run.is_char_boundary(pair[0])),
            "invalid PKU byte boundaries"
        );
        let index = dictionary(&self.dictionary)?;
        merge(run, ends, |word| index.lookup(word).is_some());
        Ok(())
    }

    /// Python's str.split also treats U+001C through U+001F as whitespace.
    /// Split before segmentation but tag the combined word sequence only once.
    pub fn cut<'a>(&self, text: &'a str) -> Result<Tokens<'a>> {
        ensure!(
            text.len() <= 4 * MAX_NODES && text.chars().count() <= MAX_NODES,
            "PKU input too long"
        );
        let mut words = Vec::new();
        let mut runs = 0;
        let mut removed = 0;
        for run in text
            .split(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
            .filter(|s| !s.is_empty())
        {
            let mut ends = self.segment(run)?;
            let n = ends.len();
            self.merge(run, &mut ends)?;
            removed += n - ends.len();
            let mut start = 0;
            for end in ends {
                words.push(&run[start..end]);
                start = end;
            }
            runs += 1;
        }
        let pairs = if words.is_empty() {
            Vec::new()
        } else {
            let tags = self.labels(Model::Pos, &words.join(" "), words.len())?;
            words
                .into_iter()
                .zip(tags)
                .map(|(w, t)| (w, POS[t as usize]))
                .collect()
        };
        Ok(Tokens {
            pairs,
            runs,
            removed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn segmentation_uses_scalar_offsets_and_first_label() {
        let text = "𠀀一乙甲Ａ";
        assert_eq!(boundaries(text, &[4, 1, 2, 0, 3]).unwrap(), [4, 10, 16]);
        for tags in [&[][..], &[0; 4], &[1; 6], &[0, 1, 2, 3, 5]] {
            assert!(boundaries(text, tags).is_err());
        }
    }
    fn apply(text: &str, keys: &[&str]) -> Vec<usize> {
        let mut ends = (1..=text.len()).collect();
        merge(text, &mut ends, |w| keys.contains(&w));
        ends
    }
    #[test]
    fn widest_first_then_left_to_right() {
        assert_eq!(apply("abcdefgh", &["abc", "bcdefgh", "ab"]), [1, 8]);
        assert_eq!(apply("abcde", &["ab", "bc", "cd", "de"]), [2, 4, 5]);
        assert_eq!(
            apply("abcdefgh", &["abcdefgh"]),
            (1..=8).collect::<Vec<_>>()
        );
        // Both child words exist: the narrower pass must keep them separate.
        let mut ends = vec![2, 4];
        merge("abcd", &mut ends, |s| ["ab", "cd", "abcd"].contains(&s));
        assert_eq!(ends, [2, 4]);
    }
    #[test]
    fn smaller_pass_can_extend_a_merge() {
        let mut ends = (1..=8).collect();
        merge("abcdefgh", &mut ends, |s| {
            ["abcdefg", "abcdefgh"].contains(&s)
        });
        assert_eq!(ends, [8]);
    }
}
