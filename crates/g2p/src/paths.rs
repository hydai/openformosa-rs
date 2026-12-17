//! Decode the pinned one- or two-best OpenFst acceptor after shortestpath.
//! The symbol-free graph is little-endian, vector version 2 with standard arcs.

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

pub const PHONE_BYTES: usize = 1123;
pub const MAX_PATH_BYTES: usize = 1 << 20;
const PHONE_SHA: [u8; 32] = [
    0x40, 0x1f, 0x9f, 0x14, 0x8e, 0x87, 0xe5, 0x29, 0xf6, 0x77, 0x3f, 0xa1, 0x1f, 0xff, 0x81, 0x34,
    0x10, 0xca, 0x34, 0x5c, 0xb8, 0xd9, 0xb9, 0x6f, 0x0f, 0x29, 0x0e, 0xf6, 0xee, 0xd5, 0xb4, 0x19,
];
const PREFIX: &[u8] = b"\xd6\xfd\xb2\x7e\x06\0\0\0vector\x08\0\0\0standard\x02\0\0\0\0\0\0\0";
const ARC: usize = 16;

pub struct Phones(Vec<String>);

#[derive(Debug, PartialEq)]
pub struct Pronunciation {
    pub text: String,
    pub score: f64,
}

struct State<'a> {
    final_cost: f32,
    arcs: &'a [u8],
    visited: u8,
}

fn take<const N: usize>(input: &mut &[u8]) -> Result<[u8; N]> {
    let (v, rest) = input
        .split_first_chunk::<N>()
        .context("truncated path graph")?;
    *input = rest;
    Ok(*v)
}

impl Phones {
    pub fn load(raw: &[u8]) -> Result<Self> {
        ensure!(
            raw.len() == PHONE_BYTES && Sha256::digest(raw).as_slice() == PHONE_SHA,
            "unexpected Mandarin phone table"
        );
        let mut table = Vec::new();
        for (i, line) in std::str::from_utf8(raw)?.lines().enumerate() {
            let (symbol, id) = line.split_once('\t').context("missing phone label")?;
            ensure!(
                id.parse::<usize>()? == i && (1..=10).contains(&symbol.len()),
                "phone label"
            );
            table.push(symbol.to_owned());
        }
        ensure!(
            table.len() == 136 && table[0] == "<eps>",
            "phone table header"
        );
        Ok(Self(table))
    }

    pub fn decode(&self, mut data: &[u8]) -> Result<Vec<Pronunciation>> {
        ensure!(data.len() <= MAX_PATH_BYTES, "oversized path graph");
        data = data
            .strip_prefix(PREFIX)
            .context("expected symbol-free standard vector v2")?;
        // Cached property bits are hints only. Check the structure ourselves.
        take::<8>(&mut data)?;
        let start = usize::try_from(u64::from_le_bytes(take(&mut data)?))?;
        let n = usize::try_from(u64::from_le_bytes(take(&mut data)?))?;
        let total = u64::from_le_bytes(take(&mut data)?);
        ensure!(
            total == 0 && start < n && n <= data.len() / 12,
            "invalid path header"
        );
        let mut states = Vec::with_capacity(n);
        let mut paths = 1;
        for _ in 0..n {
            let final_cost = f32::from_le_bytes(take(&mut data)?);
            ensure!(
                final_cost.is_finite() || final_cost == f32::INFINITY,
                "invalid final weight"
            );
            let count = u64::from_le_bytes(take(&mut data)?);
            ensure!(count <= 2, "too many arcs");
            // In a trimmed acyclic result every state can reach a final.
            // A second branch (including stopping at a prefix) gives at
            // least three paths. This bound also limits work on bad input.
            let choices = count as usize + usize::from(final_cost.is_finite());
            ensure!(choices > 0, "dead end");
            paths += choices - 1;
            ensure!(paths <= 2, "too many paths");
            let (arcs, rest) = data
                .split_at_checked(count as usize * ARC)
                .context("truncated arcs")?;
            data = rest;
            states.push(State {
                final_cost,
                arcs,
                visited: 0,
            });
        }
        ensure!(data.is_empty(), "trailing graph bytes");
        let mut result = Vec::with_capacity(paths);
        for choice in 0..paths {
            result.push(self.walk(&mut states, start, choice)?);
        }
        ensure!(states.iter().all(|s| s.visited != 0), "unreachable state");
        Ok(result)
    }

    fn walk(
        &self,
        states: &mut [State<'_>],
        mut id: usize,
        choice: usize,
    ) -> Result<Pronunciation> {
        let mut text = String::new();
        let mut cost = 0.0f32;
        let mask = 1 << choice;
        loop {
            let state = states.get_mut(id).context("invalid destination")?;
            ensure!(state.visited & mask == 0, "cycle in output paths");
            state.visited |= mask;
            // Pynini enumerates a final prefix first, then arcs in storage
            // order. Destinations need not follow the current state number.
            if state.final_cost.is_finite() && (choice == 0 || state.arcs.is_empty()) {
                cost += state.final_cost;
                ensure!(cost.is_finite(), "nonfinite score");
                // float(Weight) goes through OpenFst's nine significant
                // decimal digits. A direct f32 -> f64 cast changes scores.
                let score = format!("{cost:.8e}").parse()?;
                return Ok(Pronunciation { text, score });
            }
            let offset = if state.arcs.len() == 2 * ARC {
                choice * ARC
            } else {
                0
            };
            let mut arc = &state.arcs[offset..];
            let input = u32::from_le_bytes(take(&mut arc)?);
            let label = u32::from_le_bytes(take(&mut arc)?);
            let weight = f32::from_le_bytes(take(&mut arc)?);
            id = u32::from_le_bytes(take(&mut arc)?) as usize;
            ensure!(input == label && weight.is_finite(), "invalid acceptor arc");
            cost += weight;
            if label != 0 {
                let symbol = self.0.get(label as usize).context("unknown phone label")?;
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(symbol);
            }
        }
    }

    /// Write one or two (byte length: u32, score: f64, UTF-8) records, little-endian.
    /// Parsing and size checks finish before any caller-owned bytes are changed.
    pub fn write(&self, graph: &[u8], out: &mut [u8]) -> Result<usize> {
        let n = self.write_or_size(graph, out)?;
        ensure!(out.len() >= n, "short path output buffer");
        Ok(n)
    }

    /// Like write, returning the required capacity without writing on a short buffer.
    pub fn write_or_size(&self, graph: &[u8], out: &mut [u8]) -> Result<usize> {
        write_records(&self.decode(graph)?, out)
    }
}

/// Serialize validated D53 records, keeping a short buffer untouched.
pub(crate) fn write_records(paths: &[Pronunciation], out: &mut [u8]) -> Result<usize> {
    let n = paths.iter().map(|p| 12 + p.text.len()).sum();
    ensure!(n <= MAX_PATH_BYTES, "oversized phone records");
    if out.len() < n {
        return Ok(n);
    }
    let mut offset = 0;
    for p in paths {
        let len = p.text.len();
        out[offset..offset + 4].copy_from_slice(&(len as u32).to_le_bytes());
        out[offset + 4..offset + 12].copy_from_slice(&p.score.to_le_bytes());
        offset += 12;
        out[offset..offset + len].copy_from_slice(p.text.as_bytes());
        offset += len;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    const INF: f32 = f32::INFINITY;
    type TestState<'a> = (f32, &'a [(u32, f32, u32)]);

    fn table() -> Phones {
        Phones(vec!["<eps>".into(), "a".into(), "ó".into(), "ŋ".into()])
    }

    fn graph(start: u64, states: &[TestState<'_>]) -> Vec<u8> {
        let mut data = PREFIX.to_vec();
        for field in [0u64, start, states.len() as u64, 0] {
            data.extend(field.to_le_bytes());
        }
        for &(cost, arcs) in states {
            data.extend(cost.to_le_bytes());
            data.extend((arcs.len() as u64).to_le_bytes());
            for &(label, weight, next) in arcs {
                data.extend(label.to_le_bytes());
                data.extend(label.to_le_bytes());
                data.extend(weight.to_le_bytes());
                data.extend(next.to_le_bytes());
            }
        }
        data
    }

    #[test]
    fn ordered_tie_with_shared_tail_and_backwards_arcs() {
        let raw = graph(
            3,
            &[
                (0.25, &[]),
                (INF, &[(3, 1., 0)]),
                (INF, &[(2, 0.5, 1), (1, 0.5, 1)]),
                (INF, &[(0, 0.25, 2)]),
            ],
        );
        let paths = table().decode(&raw).unwrap();
        assert_eq!(
            paths,
            [
                Pronunciation {
                    text: "ó ŋ".into(),
                    score: 2.0
                },
                Pronunciation {
                    text: "a ŋ".into(),
                    score: 2.0
                },
            ]
        );
    }

    #[test]
    fn final_prefix_and_empty_label() {
        let raw = graph(0, &[(INF, &[(1, 0., 1)]), (2., &[(2, 0., 2)]), (0., &[])]);
        let paths = table().decode(&raw).unwrap();
        assert_eq!(paths[0].text, "a");
        assert_eq!(paths[0].score, 2.);
        assert_eq!(paths[1].text, "a ó");
        assert_eq!(paths[1].score, 0.);
        assert_eq!(table().decode(&graph(0, &[(0., &[])])).unwrap()[0].text, "");
    }

    #[test]
    fn tropical_accumulation_and_nine_significant_digits() {
        let raw = graph(
            0,
            &[
                (INF, &[(1, 16777216., 1)]),
                (INF, &[(0, 1., 2)]),
                (INF, &[(0, -16777216., 3)]),
                (0.1, &[]),
            ],
        );
        let paths = table().decode(&raw).unwrap();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].score, 0.100000001);
        assert_ne!(paths[0].score, 0.1f32 as f64);
    }

    #[test]
    fn bounded_reply_is_atomic_and_counts_utf8_bytes() {
        let raw = graph(0, &[(INF, &[(2, 0., 1)]), (1.5, &[])]);
        let mut out = [42; 15];
        let table = table();
        assert!(table.write(&raw, &mut out[..13]).is_err());
        assert!(table.write(&raw[..raw.len() - 1], &mut out).is_err());
        assert_eq!(out, [42; 15]);
        assert_eq!(table.write(&raw, &mut out).unwrap(), 14);
        assert_eq!(&out[..4], &2u32.to_le_bytes());
        assert_eq!(&out[4..12], &1.5f64.to_le_bytes());
        assert_eq!(&out[12..14], "ó".as_bytes());
        assert_eq!(out[14], 42);
    }

    #[test]
    fn rejects_truncation_oversize_and_forged_counts() {
        let raw = graph(0, &[(INF, &[(1, 0., 1)]), (0., &[])]);
        let table = table();
        for n in 0..raw.len() {
            assert!(table.decode(&raw[..n]).is_err(), "cut {n}");
        }
        for i in [0, 4, 8, 14, 18, 26, 30, 42, 50, 58, 70, 78, 90] {
            let mut bad = raw.clone();
            bad[i] ^= 0xff;
            assert!(table.decode(&bad).is_err(), "field {i}");
        }
        let mut bad = raw;
        bad.push(0);
        assert!(table.decode(&bad).is_err());
        bad.resize(MAX_PATH_BYTES + 1, 0);
        assert!(table.decode(&bad).is_err());
        assert!(Phones::load(&[0; PHONE_BYTES]).is_err());
    }

    #[test]
    fn invalid_labels_weights_and_destinations() {
        for (l, w, d) in [
            (4, 0., 1),
            (1, f32::NAN, 1),
            (0, INF, 1),
            (0, -INF, 1),
            (1, 0., 2),
        ] {
            assert!(
                table()
                    .decode(&graph(0, &[(INF, &[(l, w, d)]), (0., &[])]))
                    .is_err()
            );
        }
        for cost in [-INF, f32::NAN, f32::MAX] {
            assert!(
                table()
                    .decode(&graph(0, &[(INF, &[(1, f32::MAX, 1)]), (cost, &[])]))
                    .is_err()
            );
        }
    }

    #[test]
    fn cycles_dead_ends_unreachable_and_excess_paths() {
        for raw in [
            graph(0, &[]),
            graph(0, &[(INF, &[])]),
            graph(0, &[(0., &[]), (0., &[])]),
            graph(0, &[(INF, &[(0, 0., 1)]), (INF, &[(2, 0., 0)])]),
            graph(0, &[(INF, &[(1, 0., 1), (2, 0., 0)]), (0., &[])]),
            graph(
                0,
                &[
                    (INF, &[(1, 0., 1), (2, 0., 1)]),
                    (0., &[(3, 0., 2)]),
                    (0., &[]),
                ],
            ),
            graph(
                0,
                &[(INF, &[(1, 0., 1), (2, 0., 1), (3, 0., 1)]), (0., &[])],
            ),
        ] {
            assert!(table().decode(&raw).is_err());
        }
    }

    #[test]
    fn deep_graph_does_not_recurse() {
        let edges: Vec<_> = (0..20000).map(|i| [(0, 0., i + 1)]).collect();
        let mut states: Vec<_> = edges.iter().map(|a| (INF, a.as_slice())).collect();
        states.push((0., &[]));
        assert_eq!(table().decode(&graph(0, &states)).unwrap()[0].score, 0.);
    }
}
