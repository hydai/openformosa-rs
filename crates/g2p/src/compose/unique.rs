//! D57. Two distinct shortest phone strings in a D56 acceptor.
//! Search the reverse graph, determinizing only the label prefixes we pop.
//! Keep the reversed tree in generation order for the D53 path decoder.

use super::{NONE, Transition, rmeps::Lattice, write_vector};
use crate::paths::MAX_PATH_BYTES;
use anyhow::{Result, ensure};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    ops::Range,
};

const DELTA: f32 = 1e-6;
const LABELS: usize = 136;
const MAX_VISITS: usize = 1 << 27;
const CACHE_MEMBERS: usize = 1 << 19;
const MAX_MEMBERS: usize = 1 << 22;
const MAX_NODES: usize = 1 << 19;
const INF: f32 = f32::INFINITY;

/// Exhausting the search budget is distinct from a spelling with no valid path.
#[derive(Debug)]
pub struct SearchLimit(&'static str);

impl std::fmt::Display for SearchLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for SearchLimit {}

// The root selects paths in heap completion order. Each later state has
// exactly one outgoing edge towards the common final (state 1).
pub struct BestPaths {
    starts: Vec<Transition>,
    edges: Vec<Transition>,
}

impl BestPaths {
    pub fn len(&self) -> usize {
        self.starts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    pub fn byte_len(&self) -> usize {
        66 + 12 * (self.edges.len() + 2) + 16 * (self.starts.len() + self.edges.len())
    }

    pub fn write(&self, out: &mut [u8]) -> Result<usize> {
        let n = self.edges.len() + 2;
        write_vector(
            out,
            self.byte_len(),
            n,
            0x8528_5001_0003,
            (0..n).map(|i| {
                let (cost, edges) = match i {
                    0 => (INF, self.starts.as_slice()),
                    1 => (0., [].as_slice()),
                    _ => (INF, &self.edges[i - 2..i - 1]),
                };
                (cost, edges.iter().copied())
            }),
        )
    }
}

struct ReverseGraph {
    distances: Vec<f32>,
    offsets: Vec<usize>,
    edges: Vec<Transition>,
}

impl ReverseGraph {
    fn incoming(&self, id: u32, visits: &mut usize) -> Result<&[Transition]> {
        let i = id as usize;
        let edges = &self.edges[self.offsets[i]..self.offsets[i + 1]];
        ensure!(edges.len() <= *visits, SearchLimit("search work limit"));
        *visits -= edges.len();
        Ok(edges)
    }

    fn new(input: &Lattice, visits: &mut usize) -> Result<Self> {
        let (n, m) = input.counts();
        ensure!(n > 0, "empty search lattice");
        let mut offsets = vec![0usize; n + 1];
        for id in 0..n {
            for a in input.state(id).unwrap().1 {
                ensure!(
                    (1..LABELS).contains(&(a.label as usize)),
                    "invalid phone arc"
                );
                offsets[a.next as usize + 1] += 1;
            }
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = offsets.clone();
        let mut edges = vec![
            Transition {
                label: 0,
                next: 0,
                cost: 0.
            };
            m
        ];
        for id in 0..n {
            for &a in input.state(id).unwrap().1 {
                let slot = &mut cursor[a.next as usize];
                edges[*slot] = Transition {
                    next: id as u32,
                    ..a
                };
                *slot += 1;
            }
        }

        // Forward distances are the remaining cost in the reversed search.
        // Reopen an improved state, using D51's state-number queue.
        let mut distances = vec![INF; n];
        distances[0] = 0.;
        let mut queued = vec![false; n];
        let mut queue = BinaryHeap::from([Reverse(0usize)]);
        while let Some(Reverse(id)) = queue.pop() {
            queued[id] = false;
            let arcs = input.state(id).unwrap().1;
            ensure!(arcs.len() <= *visits, SearchLimit("search work limit"));
            *visits -= arcs.len();
            let d = distances[id];
            for a in arcs {
                let i = a.next as usize;
                let weight = d + a.cost;
                if distances[i] > weight + DELTA {
                    distances[i] = weight;
                    if !queued[i] {
                        queued[i] = true;
                        queue.push(Reverse(i));
                    }
                }
            }
        }
        ensure!(
            distances.iter().all(|d| d.is_finite()),
            "unreachable search state"
        );
        Ok(Self {
            distances,
            offsets,
            edges,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Member {
    state: u32,
    bits: u32,
}

// Most candidate suffixes stay on the heap when the second path wins.
// Store their residuals contiguously. Canonicalize and hash only popped sets.
struct Subsets {
    ranges: Vec<Range<usize>>,
    members: Vec<Member>,
    best: Vec<f32>,
    visits: HashMap<Box<[Member]>, u8>,
}

impl Subsets {
    fn new(n: usize) -> Self {
        Self {
            ranges: Vec::new(),
            members: Vec::new(),
            best: vec![INF; n],
            visits: HashMap::new(),
        }
    }

    fn add(
        &mut self,
        entries: &[(u32, f32)],
        distances: &[f32],
        cache_limit: usize,
    ) -> Result<(usize, f32, f32)> {
        let start = self.members.len();
        let mut cost = INF;
        for &(state, weight) in entries {
            ensure!(weight.is_finite(), "invalid subset cost");
            let best = &mut self.best[state as usize];
            if *best == INF {
                ensure!(
                    self.members.len() < MAX_MEMBERS,
                    SearchLimit("search subset limit")
                );
                self.members.push(Member { state, bits: 0 });
            }
            *best = best.min(weight);
            cost = cost.min(weight);
        }
        let mut estimate = INF;
        for member in &mut self.members[start..] {
            let i = member.state as usize;
            // Quantize AFTER dividing out the common transition weight.
            let residual = ((self.best[i] - cost) / DELTA + 0.5).floor() * DELTA;
            self.best[i] = INF;
            ensure!(residual.is_finite(), "invalid residual weight");
            member.bits = residual.to_bits();
            estimate = estimate.min(distances[i] + residual);
        }
        // Keep the transition and its rank on the frontier. If the cache is
        // full, its members can be reconstructed from the expanded parent.
        if self.members.len() > cache_limit {
            self.members.truncate(start);
            return Ok((DEFERRED, cost, estimate));
        }
        let id = self.ranges.len();
        self.ranges.push(start..self.members.len());
        Ok((id, cost, estimate))
    }

    fn expand(&mut self, subset: usize) -> Option<&[Member]> {
        let members = &mut self.members[self.ranges[subset].clone()];
        members.sort_unstable_by_key(|m| m.state);
        if let Some(count) = self.visits.get_mut(&*members) {
            if *count == 2 {
                return None;
            }
            *count += 1;
        } else {
            self.visits.insert(Box::from(&*members), 1);
        }
        Some(members)
    }
}

const DEFERRED: usize = usize::MAX - 1;
const COMPLETE: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Path {
    subset: usize,
    cost: f32,
    rank: f32,
    edge: Transition,
}

impl Path {
    // Completed paths lose near ties to a partial path. A secondary ordering
    // on state number or insertion index would change the released tie cases.
    fn worse(&self, other: &Self) -> bool {
        match (self.subset == COMPLETE, other.subset == COMPLETE) {
            (true, false) => other.rank <= self.rank + DELTA,
            (false, true) => self.rank > other.rank + DELTA,
            _ => self.rank > other.rank,
        }
    }
}

// The pinned macOS heap moves the preferred child up to the hole, selecting
// the left child on ties, then bubbles up the former last element.
#[derive(Default)]
struct Agenda {
    paths: Vec<Path>,
    heap: Vec<usize>,
}

impl Agenda {
    fn up(&mut self, mut slot: usize) {
        while slot > 0 {
            let parent = (slot - 1) / 2;
            if !self.paths[self.heap[parent]].worse(&self.paths[self.heap[slot]]) {
                break;
            }
            self.heap.swap(slot, parent);
            slot = parent;
        }
    }

    fn push(&mut self, subset: usize, edge: Transition, cost: f32, estimate: f32) -> Result<()> {
        let rank = cost + estimate;
        ensure!(rank.is_finite(), "nonfinite search cost");
        ensure!(
            self.paths.len() < MAX_NODES,
            SearchLimit("search frontier limit")
        );
        self.heap.push(self.paths.len());
        self.paths.push(Path {
            subset,
            edge,
            cost,
            rank,
        });
        self.up(self.heap.len() - 1);
        Ok(())
    }

    fn pop(&mut self) -> Option<(usize, Path)> {
        let &id = self.heap.first()?;
        let mut hole = 0;
        while 2 * hole + 1 < self.heap.len() {
            let mut child = 2 * hole + 1;
            if child + 1 < self.heap.len()
                && self.paths[self.heap[child]].worse(&self.paths[self.heap[child + 1]])
            {
                child += 1;
            }
            self.heap[hole] = self.heap[child];
            hole = child;
        }
        let last = self.heap.pop().unwrap();
        if hole < self.heap.len() {
            self.heap[hole] = last;
            self.up(hole);
        }
        Some((id, self.paths[id]))
    }

    fn finish(self, complete: &[usize]) -> Result<BestPaths> {
        ensure!(!complete.is_empty(), "no successful path");
        let mut numbers = vec![NONE; self.paths.len()];
        for &path in complete {
            let mut id = path;
            while numbers[id] == NONE {
                numbers[id] = 0;
                let next = self.paths[id].edge.next;
                if next == 1 {
                    break;
                }
                id = next as usize - 2;
            }
        }
        let mut edges = Vec::new();
        for (id, p) in self.paths.into_iter().enumerate() {
            if numbers[id] != NONE {
                numbers[id] = edges.len() as u32 + 2;
                let mut edge = p.edge;
                if edge.next != 1 {
                    edge.next = numbers[edge.next as usize - 2];
                }
                edges.push(edge);
            }
        }
        let starts = complete
            .iter()
            .map(|&id| Transition {
                label: 0,
                next: numbers[id],
                cost: 0.,
            })
            .collect();
        let paths = BestPaths { starts, edges };
        ensure!(
            paths.byte_len() <= MAX_PATH_BYTES,
            SearchLimit("oversized shortest paths")
        );
        Ok(paths)
    }
}

impl Lattice {
    /// Match the fixed state-queue, unique, two-best Mandarin search.
    pub fn two_unique(&self) -> Result<BestPaths> {
        self.search(MAX_VISITS, CACHE_MEMBERS)
    }

    fn search(&self, mut visits: usize, cache_limit: usize) -> Result<BestPaths> {
        let graph = ReverseGraph::new(self, &mut visits)?;
        let mut sets = Subsets::new(self.counts().0);
        let mut agenda = Agenda::default();
        let mut complete = Vec::new();
        let mut buckets: [Vec<(u32, f32)>; LABELS] = std::array::from_fn(|_| Vec::new());
        let mut labels = Vec::new();

        // Collapse the new reverse start's epsilon arcs into one transition.
        let finals: Vec<_> = (0..self.counts().0)
            .filter_map(|i| {
                let cost = self.state(i).unwrap().0;
                cost.is_finite().then_some((i as u32, cost))
            })
            .collect();
        let (root, cost, estimate) = sets.add(&finals, &graph.distances, MAX_MEMBERS)?;
        agenda.push(
            root,
            Transition {
                label: 0,
                next: 1,
                cost,
            },
            cost,
            estimate,
        )?;

        while let Some((id, path)) = agenda.pop() {
            if path.subset == COMPLETE {
                complete.push(id);
                if complete.len() == 2 {
                    break;
                }
                continue;
            }
            let mut subset = path.subset;
            if subset == DEFERRED {
                let parent = agenda.paths[path.edge.next as usize - 2].subset;
                let entries = &mut buckets[path.edge.label as usize];
                for m in &sets.members[sets.ranges[parent].clone()] {
                    let d = f32::from_bits(m.bits);
                    for a in graph.incoming(m.state, &mut visits)? {
                        if a.label == path.edge.label {
                            entries.push((a.next, d + a.cost));
                        }
                    }
                }
                let (saved, cost, _) = sets.add(entries, &graph.distances, MAX_MEMBERS)?;
                entries.clear();
                ensure!(cost == path.edge.cost, "inconsistent deferred transition");
                agenda.paths[id].subset = saved;
                subset = saved;
            }
            let Some(members) = sets.expand(subset) else {
                continue;
            };
            let mut final_cost = INF;
            for member in members {
                let state = member.state as usize;
                let d = f32::from_bits(member.bits);
                if state == 0 {
                    final_cost = d;
                }
                for a in graph.incoming(member.state, &mut visits)? {
                    let bucket = &mut buckets[a.label as usize];
                    if bucket.is_empty() {
                        labels.push(a.label);
                    }
                    bucket.push((a.next, d + a.cost));
                }
            }
            let next = id as u32 + 2;
            labels.sort_unstable();
            for label in labels.drain(..) {
                let entries = &mut buckets[label as usize];
                let (subset, cost, estimate) = sets.add(entries, &graph.distances, cache_limit)?;
                entries.clear();
                agenda.push(
                    subset,
                    Transition { label, next, cost },
                    path.cost + cost,
                    estimate,
                )?;
            }
            if final_cost.is_finite() {
                agenda.push(
                    COMPLETE,
                    Transition {
                        label: 0,
                        next,
                        cost: final_cost,
                    },
                    path.cost + final_cost,
                    0.,
                )?;
            }
        }
        agenda.finish(&complete)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    // Full symbol-free D51 vectors, including the superinitial weights, shared
    // suffix, order after trimming and every rounded residual. See D57 checks.
    fn check(
        edges: &[(usize, u32, u16, f32)],
        finals: &[(usize, f32)],
        count: usize,
        expected: &str,
    ) {
        let lattice = Lattice::test_lattice(edges, finals);
        let best = lattice.two_unique().unwrap();
        let deferred = lattice.search(MAX_VISITS, 0).unwrap();
        let mut a = vec![0; best.byte_len()];
        let mut b = vec![0; deferred.byte_len()];
        best.write(&mut a).unwrap();
        deferred.write(&mut b).unwrap();
        assert_eq!(a, b);
        assert_eq!(best.len(), count);
        let mut buf = vec![77u8; best.byte_len() + 1];
        assert!(best.write(&mut buf[..best.byte_len() - 1]).is_err());
        assert!(buf.iter().all(|&v| v == 77));
        let size = best.write(&mut buf).unwrap();
        assert_eq!(buf[size], 77);
        let h: String = Sha256::digest(&buf[..size])
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect();
        assert_eq!(h, expected);
    }

    #[test]
    fn tie() {
        check(
            &[(0, 2, 7, 1.), (0, 1, 3, 1.), (0, 3, 5, 1.)],
            &[(1, 0.), (2, 0.), (3, 0.)],
            2,
            "c5008d5689749bae53e6026fa3ef4617b4703c287ac6400f485fefd3a8378604",
        );
    }

    #[test]
    fn duplicate() {
        check(
            &[(0, 1, 4, 0.), (0, 2, 4, 1.), (0, 1, 5, 2.)],
            &[(1, 0.), (2, 0.)],
            2,
            "c62d0c6169c46d585fac640de12ed84c8fee46d93da410618822d8996ea9df6f",
        );
    }

    #[test]
    fn prefix() {
        check(
            &[(0, 2, 3, 0.), (2, 1, 2, 1.), (2, 1, 5, 1.)],
            &[(1, 0.), (2, 1.)],
            2,
            "b93790443eafd8d7e1c3fe7d997a62f71c620c894c8202044aa2ba93167735a9",
        );
    }

    #[test]
    fn cycle() {
        check(
            &[(0, 1, 9, 0.), (1, 1, 5, 1.), (1, 2, 6, 0.)],
            &[(2, 0.)],
            2,
            "a30383cb51202051b01e6a8630b8ddb3debb33120750e4f998ad089deb8eecfb",
        );
    }

    #[test]
    fn single() {
        check(
            &[(0, 1, 2, 0.5), (0, 1, 2, 1.)],
            &[(1, 0.25)],
            1,
            "94421efa8b6bd08789cd88d1495e4a104a6c480a384351d5854b150324ecc41a",
        );
    }

    #[test]
    fn residual() {
        check(
            &[
                (0, 1, 4, 0.17),
                (0, 2, 3, 0.047),
                (1, 3, 7, 0.4537607),
                (2, 3, 7, 0.5),
            ],
            &[(1, 0.3), (3, 0.01)],
            2,
            "e64410ab6940b6d283f7d38afef4604ce624caf25ddbe3ac83a2a88d6a1b0387",
        );
    }

    #[test]
    fn repeat() {
        check(
            &[(0, 1, 4, 0.5), (1, 1, 3, 0.125), (1, 2, 2, 1.2)],
            &[(2, 0.1)],
            2,
            "7613d81342973ab3ea0c6d04045d0a545b56b3dfdcbcc02fcfa8145e59dd10db",
        );
    }

    #[test]
    fn near() {
        check(
            &[(0, 1, 2, 1.1), (0, 1, 3, 1.1000005), (0, 1, 4, 1.100001)],
            &[(1, 0.15)],
            2,
            "dc6589ae2610c7542e317b00a28657ccdae5bf1edd40b14d875940c120f34cee",
        );
    }

    #[test]
    fn start() {
        check(
            &[(0, 1, 7, 1.), (1, 0, 9, 0.5)],
            &[(0, 0.125), (1, 0.5)],
            2,
            "f4562ae3c0787298814cfefdfc64906018516a04c07f0dc70aa686e5633cba9f",
        );
    }

    #[test]
    fn bad_inputs() {
        assert!(Lattice::default().two_unique().is_err());
        for label in [0, 136] {
            assert!(
                Lattice::test_lattice(&[(0, 1, label, 1.)], &[(1, 0.)])
                    .two_unique()
                    .is_err()
            );
        }
        let g = Lattice::test_lattice(&[(0, 1, 1, 1.)], &[(1, 0.)]);
        assert!(g.search(0, CACHE_MEMBERS).is_err());
        assert!(
            g.search(1, CACHE_MEMBERS)
                .err()
                .unwrap()
                .is::<SearchLimit>()
        );
        assert!(g.search(2, CACHE_MEMBERS).is_ok());
    }
}
