//! Borrowed view of the pinned, presorted Mandarin G2P rule.
//! State offsets and arcs stay in the same backing allocation. All fields
//! are little-endian. Weights are preserved bit-for-bit across conversion.

use crate::{Alphabet, paths::Phones};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};

pub const STATES: usize = 952090;
pub const ARCS: usize = 1698598;
pub const RULE_BYTES: usize = 20 + STATES * 8 + ARCS * 12;
pub const FST_BYTES: usize = 66 + STATES * 12 + ARCS * 16;
const DIGEST: [u8; 32] = [
    0x91, 0x96, 0x61, 0x37, 0x5b, 0x85, 0xf7, 0x0a, 0x28, 0x46, 0xc8, 0x90, 0xd0, 0x22, 0xd5, 0xf0,
    0xf4, 0xe3, 0x82, 0xa4, 0x31, 0x6f, 0x72, 0xb6, 0x71, 0x17, 0xa2, 0x57, 0x2f, 0x58, 0x5b, 0x94,
];

/// A single immutable copy for an in-process host that cannot lend its
/// input buffer beyond the initialization call.
pub struct RuleData(Box<[u8]>);

impl RuleData {
    pub fn load(data: &[u8], graphemes: &[u8], phones: &[u8]) -> Result<Self> {
        Rule::load(data, graphemes, phones)?;
        Ok(Self(data.into()))
    }

    pub fn view(&self) -> Rule<'_> {
        let (nodes, edges) = self.0[20..].split_at(STATES * 8);
        Rule {
            states: nodes.as_chunks::<8>().0,
            arcs: edges.as_chunks::<12>().0,
            start: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Rule<'a> {
    states: &'a [[u8; 8]],
    arcs: &'a [[u8; 12]],
    start: u32,
}

#[derive(Clone, Copy)]
pub struct State<'a> {
    pub final_cost: f32,
    edges: &'a [[u8; 12]],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arc {
    pub input: u16,
    pub output: u16,
    pub cost: f32,
    pub next: u32,
}

fn u32le(raw: &[u8]) -> u32 {
    u32::from_le_bytes(raw.try_into().expect("fixed-width rule field"))
}

fn label(edge: &[u8; 12]) -> u16 {
    u16::from_le_bytes([edge[0], edge[1]])
}

fn arc(edge: &[u8; 12]) -> Arc {
    Arc {
        input: label(edge),
        output: u16::from_le_bytes([edge[2], edge[3]]),
        cost: f32::from_bits(u32le(&edge[4..8])),
        next: u32le(&edge[8..]),
    }
}

impl<'a> State<'a> {
    pub fn arcs(&self) -> impl ExactSizeIterator<Item = Arc> + 'a {
        self.edges.iter().map(arc)
    }

    /// Return the entire equal-label range in original Pynini order.
    pub fn matching(&self, input: u16) -> impl ExactSizeIterator<Item = Arc> + 'a {
        let lo = self.edges.partition_point(|e| label(e) < input);
        let n = self.edges[lo..].partition_point(|e| label(e) == input);
        self.edges[lo..lo + n].iter().map(arc)
    }
}

impl<'a> Rule<'a> {
    pub fn load(data: &'a [u8], graphemes: &[u8], phones: &[u8]) -> Result<Self> {
        ensure!(data.len() == RULE_BYTES, "wrong rule size");
        Alphabet::load(graphemes)?;
        Phones::load(phones)?;
        ensure!(
            Sha256::digest(data).as_slice() == DIGEST,
            "wrong rule digest"
        );
        let rule = Self::parse(data)?;
        ensure!(
            rule.start == 0 && rule.states.len() == STATES && rule.arcs.len() == ARCS,
            "wrong pinned rule"
        );
        Ok(rule)
    }

    pub(crate) fn parse(data: &'a [u8]) -> Result<Self> {
        ensure!(
            data.len() >= 20 && &data[..8] == b"OFMRULE1",
            "wrong rule header"
        );
        let count = u32le(&data[8..12]) as usize;
        let total = u32le(&data[12..16]) as usize;
        let start = u32le(&data[16..20]);
        ensure!(
            (start as usize) < count && count <= STATES && total <= ARCS,
            "invalid rule counts"
        );
        ensure!(
            data.len() == 20 + count * 8 + total * 12,
            "truncated or trailing rule bytes"
        );
        let (nodes, edges) = data[20..].split_at(count * 8);
        let states = nodes.as_chunks::<8>().0;
        let arcs = edges.as_chunks::<12>().0;
        ensure!(u32le(&states[0][..4]) == 0, "missing first arc");
        let rule = Self {
            states,
            arcs,
            start,
        };
        for id in 0..count {
            let state = rule
                .state(id as u32)
                .ok_or_else(|| anyhow::anyhow!("invalid state offset"))?;
            ensure!(
                state.final_cost.is_finite() || state.final_cost == f32::INFINITY,
                "invalid final cost"
            );
            let mut last = 0;
            for e in state.arcs() {
                ensure!(
                    e.input >= last && e.input < 642 && e.output < 136,
                    "wrong label or order"
                );
                ensure!(
                    e.cost.is_finite() && (e.next as usize) < count,
                    "invalid rule arc"
                );
                last = e.input;
            }
        }
        Ok(rule)
    }

    pub fn start(&self) -> u32 {
        self.start
    }

    pub fn state(&self, id: u32) -> Option<State<'a>> {
        let i = id as usize;
        let state = self.states.get(i)?;
        let first = u32le(&state[..4]) as usize;
        let end = self
            .states
            .get(i + 1)
            .map_or(self.arcs.len(), |s| u32le(&s[..4]) as usize);
        Some(State {
            final_cost: f32::from_bits(u32le(&state[4..])),
            edges: self.arcs.get(first..end)?,
        })
    }

    /// Serialize an independent standard vector for the existing Pynini composer.
    /// Do not claim cached ordering properties. The receiver checks these.
    pub fn write_fst(&self, out: &mut [u8]) -> Result<usize> {
        let n = 66 + self.states.len() * 12 + self.arcs.len() * 16;
        ensure!(out.len() >= n, "short rule output");
        out[..34].copy_from_slice(
            b"\xd6\xfd\xb2\x7e\x06\0\0\0vector\x08\0\0\0standard\x02\0\0\0\0\0\0\0",
        );
        out[34..42].copy_from_slice(&3u64.to_le_bytes());
        out[42..50].copy_from_slice(&u64::from(self.start).to_le_bytes());
        out[50..58].copy_from_slice(&(self.states.len() as u64).to_le_bytes());
        out[58..66].fill(0);
        let mut p = 66;
        for id in 0..self.states.len() {
            let state = self.state(id as u32).expect("validated state");
            out[p..p + 4].copy_from_slice(&state.final_cost.to_le_bytes());
            out[p + 4..p + 12].copy_from_slice(&(state.edges.len() as u64).to_le_bytes());
            p += 12;
            for edge in state.arcs() {
                out[p..p + 4].copy_from_slice(&u32::from(edge.input).to_le_bytes());
                out[p + 4..p + 8].copy_from_slice(&u32::from(edge.output).to_le_bytes());
                out[p + 8..p + 12].copy_from_slice(&edge.cost.to_le_bytes());
                out[p + 12..p + 16].copy_from_slice(&edge.next.to_le_bytes());
                p += 16;
            }
        }
        debug_assert_eq!(p, n);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<u8> {
        let mut data = b"OFMRULE1".to_vec();
        for field in [
            3u32,
            4,
            0,
            0,
            f32::INFINITY.to_bits(),
            3,
            0,
            3,
            1.5f32.to_bits(),
        ] {
            data.extend(field.to_le_bytes());
        }
        for (a, b, c, d) in [
            (0u16, 0u16, 0.25f32, 0u32),
            (4, 7, 0.5, 2),
            (4, 2, -0.0, 1),
            (9, 0, 1., 0),
        ] {
            data.extend(a.to_le_bytes());
            data.extend(b.to_le_bytes());
            data.extend(c.to_le_bytes());
            data.extend(d.to_le_bytes());
        }
        data
    }

    #[test]
    fn stable_ranges_empty_state_and_loops() {
        let bytes = fixture();
        let r = Rule::parse(&bytes).unwrap();
        let s = r.state(r.start()).unwrap();
        assert_eq!(s.matching(0).next().unwrap().next, 0);
        assert_eq!(s.matching(4).map(|a| a.output).collect::<Vec<_>>(), [7, 2]);
        assert_eq!(
            s.matching(4).last().unwrap().cost.to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(s.matching(5).len(), 0);
        assert_eq!(r.state(1).unwrap().arcs().len(), 0);
        assert_eq!(r.state(2).unwrap().final_cost, 1.5);
        assert_eq!(r.state(2).unwrap().matching(9).len(), 1);
        assert!(r.state(u32::MAX).is_none());
    }

    #[test]
    fn vector_bits_and_output_bounds() {
        let bytes = fixture();
        let r = Rule::parse(&bytes).unwrap();
        let mut raw = [99; 167];
        assert!(r.write_fst(&mut raw[..165]).is_err());
        assert_eq!(raw, [99; 167]);
        assert_eq!(r.write_fst(&mut raw).unwrap(), 166);
        assert_eq!(&raw[8..14], b"vector");
        assert_eq!(u32le(&raw[66..70]), f32::INFINITY.to_bits());
        assert_eq!(u32le(&raw[70..74]), 3);
        assert_eq!(u32le(&raw[98..102]), 7);
        assert_eq!(u32le(&raw[114..118]), 2);
        assert_eq!(u32le(&raw[118..122]), (-0.0f32).to_bits());
        assert_eq!(raw[166], 99);
    }

    #[test]
    fn bad_header_and_length() {
        let mut data = fixture();
        for i in 0..data.len() {
            assert!(Rule::parse(&data[..i]).is_err());
        }
        for index in [0, 7, 8, 12, 16] {
            data[index] ^= 0xff;
            assert!(Rule::parse(&data).is_err());
            data[index] ^= 0xff;
        }
        data.push(0);
        assert!(Rule::parse(&data).is_err());
        assert!(Rule::load(&data, &[], &[]).is_err());
    }

    #[test]
    fn invalid_offsets_weights_and_arcs() {
        let bytes = fixture();
        for (at, value) in [
            (20, 1u32),
            (24, f32::NAN.to_bits()),
            (28, 5),
            (36, 2),
            (44, 642),
            (44, 136 << 16),
            (48, f32::INFINITY.to_bits()),
            (52, 3),
            (56, 10),
            (68, 1),
        ] {
            let mut data = bytes.clone();
            data[at..at + 4].copy_from_slice(&value.to_le_bytes());
            assert!(Rule::parse(&data).is_err(), "field {at}");
        }
    }
}
