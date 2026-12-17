// Rust adaptation of the spacy-pkuseg feature and decoding pipeline. See THIRD_PARTY_NOTICES.md.
//! PKU segmentation and POS decoding for the pinned V2 frontend.
//! Feature rows and weights are borrowed. Only the backpointers grow
//! with sequence length, one byte per node and tag.
pub mod features;
mod tokenizer;
pub use tokenizer::{Tokenizer, Tokens};

use anyhow::{Result, ensure};

/// Match the maximum V2 input length even for a single ASCII run.
pub const MAX_NODES: usize = 262_144;

#[derive(Debug)]
pub struct Path {
    pub tags: Vec<u8>,
    pub score: f64,
}

/// The two pinned tables have different feature and label vocabularies.
#[derive(Clone, Copy)]
pub enum Model {
    Segmentation,
    Pos,
}

impl Model {
    pub const fn weights(self) -> usize {
        match self {
            Self::Segmentation => (937_701 + 5) * 5,
            Self::Pos => (166_261 + 35) * 35,
        }
    }

    /// Decode sparse rows. Offsets count feature IDs, including the trailing
    /// end offset. Empty rows and repeated features are significant.
    pub fn decode(self, weights: &[f64], offsets: &[u32], ids: &[u32]) -> Result<Path> {
        ensure!(
            weights.len() == self.weights(),
            "unexpected PKU weight length"
        );
        match self {
            Self::Segmentation => decode::<5>(weights, offsets, ids),
            Self::Pos => decode::<35>(weights, offsets, ids),
        }
    }
}

fn decode<const N: usize>(weights: &[f64], offsets: &[u32], ids: &[u32]) -> Result<Path> {
    ensure!(
        (2..=MAX_NODES + 1).contains(&offsets.len())
            && offsets[0] == 0
            && offsets[offsets.len() - 1] as usize == ids.len(),
        "invalid PKU feature offsets"
    );
    let (table, transitions) = weights.split_at(weights.len() - N * N);
    let rows = table.as_chunks::<N>().0;
    let edges = transitions.as_chunks::<N>().0;
    let len = offsets.len() - 1;
    let mut back = vec![[0u8; N]; len - 1];
    let mut best = [0.0; N];
    for i in (0..len).rev() {
        let Some(features) = ids.get(offsets[i] as usize..offsets[i + 1] as usize) else {
            anyhow::bail!("invalid PKU feature row");
        };
        let mut local = [0.0; N];
        for &id in features {
            let Some(row) = rows.get(id as usize) else {
                anyhow::bail!("invalid PKU feature index");
            };
            for (sum, w) in local.iter_mut().zip(row) {
                *sum += w;
            }
        }
        ensure!(
            local.iter().all(|s| s.is_finite()),
            "non-finite PKU feature score"
        );
        if i == len - 1 {
            best = local;
            continue;
        }
        let mut current = [f64::NEG_INFINITY; N];
        // The next tag is the major index of the transition weights.
        // Keep the release addition order and prefer the LAST tied successor.
        for (next, (&suffix, edge)) in best.iter().zip(edges).enumerate() {
            for tag in 0..N {
                let value = (suffix + local[tag]) + (1.0 + edge[tag]);
                if value >= current[tag] {
                    current[tag] = value;
                    back[i][tag] = next as u8;
                }
            }
        }
        ensure!(
            current.iter().all(|s| s.is_finite()),
            "non-finite PKU path score"
        );
        best = current;
    }
    // The initial tag instead takes the FIRST maximum.
    let mut first = 0;
    for tag in 1..N {
        if best[tag] > best[first] {
            first = tag;
        }
    }
    let mut tags = Vec::with_capacity(len);
    tags.push(first as u8);
    for row in back {
        tags.push(row[tags[tags.len() - 1] as usize]);
    }
    Ok(Path {
        tags,
        score: best[first].min(300.0).exp(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn different_tie_rules_at_first_and_following_nodes() -> Result<()> {
        for len in [1, 2, 4, 32] {
            let path = decode::<3>(&[0.; 9], &vec![0; len + 1], &[])?;
            assert_eq!(path.tags[0], 0);
            assert!(path.tags[1..].iter().all(|&t| t == 2));
            assert_eq!(path.score, ((len - 1) as f64).exp());
        }
        Ok(())
    }

    #[test]
    fn asymmetric_edges_and_duplicate_features() -> Result<()> {
        // Feature 0 favors tag 0. The best edge is 0 -> 1.
        let w = [2., -2., 0., -1., 3., 0.];
        let p = decode::<2>(&w, &[0, 2, 2], &[0, 0])?;
        assert_eq!(p.tags, [0, 1]);
        assert_eq!(p.score, 8f64.exp());
        Ok(())
    }

    #[test]
    fn feature_order_and_exp_cap() -> Result<()> {
        let w = [1e18, 0., 1., 0., -1e18, 0., 400., 0., 0., 0., 0., 0.];
        assert_eq!(decode::<2>(&w, &[0, 3], &[0, 1, 2])?.score, 1.);
        assert_eq!(decode::<2>(&w, &[0, 3], &[0, 2, 1])?.score, 1f64.exp());
        assert_eq!(decode::<2>(&w, &[0, 1], &[3])?.score, 300f64.exp());
        Ok(())
    }

    #[test]
    fn reject_bad_rows_and_weights() {
        let w = [1.; 6];
        for offsets in [&[][..], &[0], &[1, 1], &[0, 2], &[0, 2, 1], &[0, 1, 0, 1]] {
            assert!(decode::<2>(&w, offsets, &[0]).is_err());
        }
        assert!(decode::<2>(&w, &[0, 1], &[1]).is_err());
        assert!(decode::<2>(&w, &[0, 1], &[u32::MAX]).is_err());
        assert!(decode::<2>(&[f64::NAN; 6], &[0, 1], &[0]).is_err());
        assert!(decode::<2>(&w, &vec![0; MAX_NODES + 2], &[]).is_err());
        assert!(Model::Pos.decode(&w, &[0, 1], &[0]).is_err());
        assert!(Model::Segmentation.decode(&w, &[0, 1], &[0]).is_err());
    }
}
