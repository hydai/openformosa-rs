//! Compose the fixed D49 spelling acceptor with the D54 Mandarin rule.
//! Only the rule can advance on epsilon. The alt_sequence filter therefore
//! never leaves its initial state. A pair of state IDs uniquely names a node.

use crate::{Graph, rule::Rule};
use anyhow::{Result, ensure};

pub const MAX_PROJECTED_BYTES: usize = 16 << 20;
const MAX_STATES: usize = 1 << 18;
const MAX_ARCS: usize = 1 << 20;
const NONE: u32 = u32::MAX;

struct Node {
    position: u32,
    state: u32,
    incoming: u32,
    collision: u32,
    first: u32,
    cost: f32,
    number: u32,
}

struct Edge {
    from: u32,
    next: u32,
    previous: u32,
    label: u16,
    cost: f32,
}

#[derive(Default)]
pub struct Projection {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    states: usize,
    arcs: usize,
}

impl Projection {
    /// Counts before and after removing states with no accepting continuation.
    pub fn counts(&self) -> (usize, usize, usize, usize) {
        (self.nodes.len(), self.edges.len(), self.states, self.arcs)
    }

    pub fn byte_len(&self) -> usize {
        if self.states == 0 {
            0
        } else {
            66 + self.states * 12 + self.arcs * 16
        }
    }

    // Both key components are already stored in the node. Index by node
    // number and compare full keys on collision, without duplicating keys.
    fn intern(&mut self, heads: &mut [u32], position: u32, state: u32) -> Result<u32> {
        let hash = position.wrapping_mul(0x9e37_79b9) ^ state;
        let head = &mut heads[(hash as usize) & (heads.len() - 1)];
        let mut id = *head;
        while id != NONE {
            let n = &self.nodes[id as usize];
            if n.position == position && n.state == state {
                return Ok(id);
            }
            id = n.collision;
        }
        ensure!(self.nodes.len() < MAX_STATES, "too many composition states");
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            position,
            state,
            incoming: NONE,
            collision: *head,
            first: 0,
            cost: f32::INFINITY,
            number: NONE,
        });
        *head = id;
        Ok(id)
    }

    // All nodes were reached from the start. Mark predecessors of every
    // successful final, then renumber in discovery order, including cycles.
    fn connect(&mut self) {
        let mut pending = Vec::new();
        for (i, n) in self.nodes.iter_mut().enumerate() {
            if n.cost.is_finite() {
                n.number = 0;
                pending.push(i);
            }
        }
        while let Some(id) = pending.pop() {
            let mut index = self.nodes[id].incoming;
            while index != NONE {
                let edge = &self.edges[index as usize];
                let source = &mut self.nodes[edge.from as usize];
                if source.number == NONE {
                    source.number = 0;
                    pending.push(edge.from as usize);
                }
                index = edge.previous;
            }
        }
        for n in &mut self.nodes {
            if n.number != NONE {
                n.number = self.states as u32;
                self.states += 1;
            }
        }
        self.arcs = self
            .edges
            .iter()
            .filter(|e| self.nodes[e.next as usize].number != NONE)
            .count();
    }

    // Filter only once per consumer, retaining the original state and arc order.
    fn connected(&self) -> impl Iterator<Item = (f32, impl Iterator<Item = Transition>)> {
        self.nodes.iter().enumerate().filter_map(move |(id, node)| {
            if node.number == NONE {
                return None;
            }
            let end = self
                .nodes
                .get(id + 1)
                .map_or(self.edges.len(), |n| n.first as usize);
            let arcs = self.edges[node.first as usize..end].iter().filter_map(|e| {
                let next = self.nodes[e.next as usize].number;
                (next != NONE).then_some(Transition {
                    label: e.label,
                    next,
                    cost: e.cost,
                })
            });
            Some((node.cost, arcs))
        })
    }

    /// Symbol-free projected OpenFst vector. Never partially write a failed call.
    pub fn write(&self, out: &mut [u8]) -> Result<usize> {
        write_vector(
            out,
            self.byte_len(),
            self.states,
            0x0500_0001_0003,
            self.connected(),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition {
    pub next: u32,
    pub cost: f32,
    pub label: u16,
}

fn write_vector<I: Iterator<Item = Transition>>(
    out: &mut [u8],
    size: usize,
    count: usize,
    properties: u64,
    states: impl Iterator<Item = (f32, I)>,
) -> Result<usize> {
    ensure!(out.len() >= size, "short vector buffer");
    if size == 0 {
        return Ok(0);
    }
    out[..34]
        .copy_from_slice(b"\xd6\xfd\xb2\x7e\x06\0\0\0vector\x08\0\0\0standard\x02\0\0\0\0\0\0\0");
    out[34..42].copy_from_slice(&properties.to_le_bytes());
    out[42..50].fill(0);
    out[50..58].copy_from_slice(&(count as u64).to_le_bytes());
    out[58..66].fill(0);
    let mut p = 66;
    for (cost, arcs) in states {
        out[p..p + 4].copy_from_slice(&cost.to_le_bytes());
        let degree_pos = p + 4;
        p += 12;
        let mut count = 0u64;
        for e in arcs {
            let label = u32::from(e.label).to_le_bytes();
            out[p..p + 4].copy_from_slice(&label);
            out[p + 4..p + 8].copy_from_slice(&label);
            out[p + 8..p + 12].copy_from_slice(&e.cost.to_le_bytes());
            out[p + 12..p + 16].copy_from_slice(&e.next.to_le_bytes());
            count += 1;
            p += 16;
        }
        out[degree_pos..degree_pos + 8].copy_from_slice(&count.to_le_bytes());
    }
    debug_assert_eq!(p, size);
    Ok(size)
}

pub mod rmeps;
pub mod unique;

impl Rule<'_> {
    pub fn project(&self, word: &Graph) -> Result<Projection> {
        let mut g = Projection::default();
        let steps = word.steps();
        if steps.is_empty() {
            return Ok(g);
        }
        // About 211 reachable pairs per retained scalar in the D54 corpus.
        // Provision a sparse power-of-two table, capped independently of input.
        let slots = (steps.len() * 512).min(MAX_STATES).next_power_of_two();
        let mut ids = vec![NONE; slots];
        g.intern(&mut ids, 0, self.start())?;
        let mut i = 0;
        while i < g.nodes.len() {
            let n = &mut g.nodes[i];
            n.first = g.edges.len() as u32;
            let pos = n.position;
            let state = self.state(n.state).expect("validated rule");
            let labels = steps.get(pos as usize).copied().unwrap_or_default();
            if pos as usize == steps.len() {
                n.cost = state.final_cost;
            }
            // Pynini orders the spelling arcs by label for composition.
            // Keep their lengths attached. Equal rule labels retain D54 order.
            let mut choices = [(0, 0), (1, labels[0]), (2, labels[1])];
            if labels[1] != 0 && labels[1] < labels[0] {
                choices.swap(1, 2);
            }
            for (delta, label) in choices {
                if delta != 0 && label == 0 {
                    continue;
                }
                for arc in state.matching(label) {
                    ensure!(g.edges.len() < MAX_ARCS, "too many composition arcs");
                    let next = g.intern(&mut ids, pos + delta, arc.next)?;
                    let incoming = &mut g.nodes[next as usize].incoming;
                    g.edges.push(Edge {
                        from: i as u32,
                        next,
                        previous: *incoming,
                        label: arc.output,
                        cost: arc.cost,
                    });
                    *incoming = g.edges.len() as u32 - 1;
                }
            }
            i += 1;
        }
        g.connect();
        ensure!(
            g.byte_len() <= MAX_PROJECTED_BYTES,
            "projected graph too large"
        );
        Ok(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<u8> {
        // State 1 can advance back to state 0 without consuming input.
        // State 4 is reachable but cannot finish. The two 3 arcs are tied.
        let mut bytes = b"OFMRULE1".to_vec();
        for n in [5u32, 8, 0] {
            bytes.extend(n.to_le_bytes());
        }
        for (offset, weight) in [
            (0u32, f32::INFINITY),
            (5, f32::INFINITY),
            (6, f32::INFINITY),
            (7, 2.),
            (8, f32::INFINITY),
        ] {
            bytes.extend(offset.to_le_bytes());
            bytes.extend(weight.to_le_bytes());
        }
        for (input, output, cost, next) in [
            (0u16, 5u16, 1f32, 1u32),
            (3, 9, 3., 3),
            (3, 2, 1., 3),
            (7, 0, 2., 2),
            (7, 4, 0., 4),
            (0, 1, 0., 0),
            (4, 8, 1., 3),
            (0, 6, 0.5, 3),
        ] {
            bytes.extend(input.to_le_bytes());
            bytes.extend(output.to_le_bytes());
            bytes.extend(cost.to_le_bytes());
            bytes.extend(next.to_le_bytes());
        }
        bytes
    }

    fn input(steps: &[[u16; 2]]) -> Graph {
        Graph {
            steps: steps.to_vec(),
            pairs: steps.iter().filter(|e| e[1] != 0).count(),
            sorted: false,
        }
    }

    #[test]
    fn unsorted_pair_parallel_arcs_cycles_and_trim() {
        let bytes = fixture();
        let rule = Rule::parse(&bytes).unwrap();
        let g = rule.project(&input(&[[7, 3], [4, 0]])).unwrap();
        assert_eq!(g.counts(), (5, 8, 4, 7));
        assert_eq!(g.byte_len(), 66 + 4 * 12 + 7 * 16);
        let mut buf = vec![255; g.byte_len() + 1];
        let n = g.write(&mut buf).unwrap();
        assert_eq!(buf[n], 255);
        let mut pos = 66;
        for (weight, arcs) in [
            (
                f32::INFINITY,
                vec![(5, 1., 1), (9, 3., 2), (2, 1., 2), (0, 2., 3)],
            ),
            (f32::INFINITY, vec![(1, 0., 0)]),
            (2., vec![(6, 0.5, 2)]),
            (f32::INFINITY, vec![(8, 1., 2)]),
        ] {
            assert_eq!(&buf[pos..pos + 4], &weight.to_le_bytes());
            assert_eq!(&buf[pos + 4..pos + 12], &(arcs.len() as u64).to_le_bytes());
            pos += 12;
            for (label, cost, next) in arcs {
                let values: [u32; 4] = [label, label, f32::to_bits(cost), next];
                for value in values {
                    assert_eq!(&buf[pos..pos + 4], &value.to_le_bytes());
                    pos += 4;
                }
            }
        }
        assert_eq!(pos, n);
    }

    #[test]
    fn no_match_and_empty() {
        let bytes = fixture();
        let rule = Rule::parse(&bytes).unwrap();
        let mut out = [42; 30];
        for steps in [input(&[]), input(&[[99, 0]]), input(&[[3, 0], [4, 0]])] {
            let g = rule.project(&steps).unwrap();
            assert_eq!(g.write(&mut out).unwrap(), 0);
        }
        assert_eq!(out, [42; 30]);
    }

    #[test]
    fn capacity_and_retry() {
        let bytes = fixture();
        let g = Rule::parse(&bytes)
            .unwrap()
            .project(&input(&[[3, 0]]))
            .unwrap();
        let n = g.byte_len();
        let mut b = vec![53; n];
        assert!(g.write(&mut b[..n - 1]).is_err());
        assert_eq!(b, vec![53; n]);
        assert_eq!(g.write(&mut b).unwrap(), n);
    }

    #[test]
    fn hash_collisions_do_not_merge_pairs() {
        let mut g = Projection::default();
        let mut heads = [NONE];
        for (p, s, k) in [
            (0, 7, 0),
            (1, 7, 1),
            (1, 6, 2),
            (0, 7, 0),
            (1, 7, 1),
            (1, 6, 2),
        ] {
            assert_eq!(g.intern(&mut heads, p, s).unwrap(), k);
        }
    }
}
