//! D56. Remove paired epsilons from a connected Mandarin output acceptor.
//! The order of expansion matters even in the tropical semiring. An already
//! expanded target contributes its rounded FP32 suffix cost and reversed arcs.

use super::{NONE, Projection, Transition, write_vector};
use anyhow::{Result, ensure};
use std::{cmp::Reverse, collections::BinaryHeap};

pub const MAX_LATTICE_BYTES: usize = 64 << 20;
const MAX_VISITS: usize = 1 << 27;
const DELTA: f32 = 1e-6;

struct State {
    cost: f32,
    arcs: Vec<Transition>,
}

#[derive(Default)]
pub struct Lattice {
    states: Vec<State>,
    arcs: usize,
}

impl Lattice {
    pub fn counts(&self) -> (usize, usize) {
        (self.states.len(), self.arcs)
    }

    pub fn state(&self, id: usize) -> Option<(f32, &[Transition])> {
        self.states.get(id).map(|s| (s.cost, s.arcs.as_slice()))
    }

    pub fn byte_len(&self) -> usize {
        if self.states.is_empty() {
            0
        } else {
            66 + self.states.len() * 12 + self.arcs * 16
        }
    }

    /// The D55 vector property mask plus all three no-epsilon flags.
    pub fn write(&self, out: &mut [u8]) -> Result<usize> {
        write_vector(
            out,
            self.byte_len(),
            self.states.len(),
            0x0500_0a81_0003,
            self.states.iter().map(|s| (s.cost, s.arcs.iter().copied())),
        )
    }
}

impl Projection {
    pub fn remove_epsilon(&self) -> Result<Lattice> {
        let states = self
            .connected()
            .map(|(cost, arcs)| State {
                cost,
                arcs: arcs.collect(),
            })
            .collect();
        remove(states, MAX_LATTICE_BYTES, MAX_VISITS)
    }
}

// Iterative Kosaraju on epsilon edges. Starting on the transpose gives
// sink components first. Within a cycle the reference expands by state ID.
fn expansion_order(states: &[State], incoming: &[Vec<usize>]) -> Vec<usize> {
    let n = states.len();
    let mut seen = vec![false; n];
    let mut finish = Vec::with_capacity(n);
    let mut dfs = Vec::new();
    for root in 0..n {
        if seen[root] {
            continue;
        }
        seen[root] = true;
        dfs.push((root, 0));
        while let Some((id, i)) = dfs.pop() {
            if let Some(&next) = incoming[id].get(i) {
                dfs.push((id, i + 1));
                if !seen[next] {
                    seen[next] = true;
                    dfs.push((next, 0));
                }
            } else {
                finish.push(id);
            }
        }
    }
    let mut order = Vec::with_capacity(n);
    for root in finish.into_iter().rev() {
        if !seen[root] {
            continue;
        }
        let start = order.len();
        seen[root] = false;
        order.push(root);
        let mut i = start;
        while i < order.len() {
            for arc in &states[order[i]].arcs {
                let next = arc.next as usize;
                if arc.label == 0 && seen[next] {
                    seen[next] = false;
                    order.push(next);
                }
            }
            i += 1;
        }
        order[start..].sort_unstable();
    }
    order
}

fn remove(mut states: Vec<State>, limit: usize, visits: usize) -> Result<Lattice> {
    if states.is_empty() {
        return Ok(Lattice::default());
    }
    let n = states.len();
    let mut incoming = vec![Vec::new(); n];
    let mut numbers = vec![NONE; n];
    numbers[0] = 0;
    for (id, state) in states.iter().enumerate() {
        for arc in &state.arcs {
            if arc.label == 0 {
                ensure!(arc.cost >= 0., "negative epsilon cost");
                incoming[arc.next as usize].push(id);
            } else {
                numbers[arc.next as usize] = 0;
            }
        }
    }
    // D55 already trimmed the graph. Only the start and destinations of
    // labeled arcs remain reachable after bypassing all epsilon-only prefixes.
    let mut count = 0;
    for number in &mut numbers {
        if *number != NONE {
            *number = count;
            count += 1;
        }
    }
    let overhead = 66 + 12 * count as usize;
    ensure!(limit >= overhead, "too many lattice states");
    let mut work = Closure::new(n, (limit - overhead) / 16, visits);
    let mut arcs = 0;
    for id in expansion_order(&states, &incoming) {
        if numbers[id] != NONE {
            let expanded = work.expand(&states, id)?;
            arcs += expanded.arcs.len();
            states[id] = expanded;
        }
    }
    let mut id = 0;
    states.retain_mut(|state| {
        let keep = numbers[id] != NONE;
        id += 1;
        if keep {
            for arc in &mut state.arcs {
                arc.next = numbers[arc.next as usize];
            }
        }
        keep
    });
    Ok(Lattice { states, arcs })
}

struct Closure {
    distance: Vec<f32>,
    queued: Vec<bool>,
    queue: BinaryHeap<Reverse<usize>>,
    visited: Vec<bool>,
    stack: Vec<usize>,
    touched: Vec<usize>,
    heads: Vec<u32>,
    links: Vec<u32>,
    remaining: usize,
    visits: usize,
}

impl Closure {
    fn new(n: usize, remaining: usize, visits: usize) -> Self {
        Self {
            distance: vec![f32::INFINITY; n],
            queued: vec![false; n],
            queue: BinaryHeap::new(),
            visited: vec![false; n],
            stack: Vec::new(),
            touched: Vec::new(),
            heads: vec![NONE; n],
            links: Vec::new(),
            remaining,
            visits,
        }
    }

    // D52 uses the smallest queued state ID. Improved distances can reopen
    // earlier states. Keep the addition and the convergence test in FP32.
    fn distances(&mut self, states: &[State], source: usize) -> Result<()> {
        self.distance[source] = 0.;
        self.queue.push(Reverse(source));
        while let Some(Reverse(id)) = self.queue.pop() {
            self.queued[id] = false;
            let arcs = &states[id].arcs;
            ensure!(arcs.len() <= self.visits, "epsilon work limit");
            self.visits -= arcs.len();
            for a in arcs {
                if a.label != 0 {
                    continue;
                }
                let next = a.next as usize;
                let candidate = self.distance[id] + a.cost;
                ensure!(candidate.is_finite(), "invalid epsilon distance");
                if self.distance[next] > candidate + DELTA {
                    self.distance[next] = candidate;
                    if !self.queued[next] {
                        self.queue.push(Reverse(next));
                        self.queued[next] = true;
                    }
                }
            }
        }
        Ok(())
    }

    // Index by destination and compare the full label on collision. A better
    // parallel edge updates its first occurrence without moving that edge.
    fn emit(&mut self, arcs: &mut Vec<Transition>, arc: Transition) -> Result<()> {
        let head = &mut self.heads[arc.next as usize];
        let mut i = *head;
        while i != NONE {
            let old = &mut arcs[i as usize];
            if old.label == arc.label {
                old.cost = old.cost.min(arc.cost);
                return Ok(());
            }
            i = self.links[i as usize];
        }
        ensure!(self.remaining > 0, "too many lattice arcs");
        self.remaining -= 1;
        self.links.push(*head);
        *head = arcs.len() as u32;
        arcs.push(arc);
        Ok(())
    }

    fn expand(&mut self, states: &[State], source: usize) -> Result<State> {
        self.distances(states, source)?;
        let mut cost = f32::INFINITY;
        let mut arcs = Vec::with_capacity(states[source].arcs.len().min(self.remaining));
        self.stack.push(source);
        while let Some(id) = self.stack.pop() {
            if self.visited[id] {
                continue;
            }
            self.visited[id] = true;
            self.touched.push(id);
            let d = self.distance[id];
            let state = &states[id];
            cost = cost.min(d + state.cost);
            for &a in &state.arcs {
                if a.label == 0 {
                    if !self.visited[a.next as usize] {
                        self.stack.push(a.next as usize);
                    }
                } else {
                    let cost = d + a.cost;
                    ensure!(cost.is_finite(), "invalid lattice cost");
                    self.emit(&mut arcs, Transition { cost, ..a })?;
                }
            }
        }
        for id in self.touched.drain(..) {
            self.visited[id] = false;
            self.distance[id] = f32::INFINITY;
        }
        for a in &arcs {
            self.heads[a.next as usize] = NONE;
        }
        self.links.clear();
        arcs.reverse();
        Ok(State { cost, arcs })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn states(edges: &[(usize, u32, u16, f32)], finals: &[(usize, f32)]) -> Vec<State> {
        let n = edges.iter().map(|e| e.1 as usize).max().unwrap() + 1;
        let mut result: Vec<_> = (0..n)
            .map(|_| State {
                cost: f32::INFINITY,
                arcs: vec![],
            })
            .collect();
        for &(i, next, label, cost) in edges {
            result[i].arcs.push(Transition { next, label, cost });
        }
        for &(i, cost) in finals {
            result[i].cost = cost;
        }
        result
    }

    impl Lattice {
        pub(crate) fn test_lattice(
            edges: &[(usize, u32, u16, f32)],
            finals: &[(usize, f32)],
        ) -> Self {
            Self {
                states: states(edges, finals),
                arcs: edges.len(),
            }
        }
    }

    fn fixture(
        edges: &[(usize, u32, u16, f32)],
        finals: &[(usize, f32)],
        expected: &[(u16, f32)],
        cost: f32,
    ) {
        let l = remove(states(edges, finals), MAX_LATTICE_BYTES, MAX_VISITS).unwrap();
        assert_eq!(l.counts(), (2, expected.len()));
        let (start, arcs) = l.state(0).unwrap();
        assert_eq!(start, f32::INFINITY);
        for (&(label, cost), arc) in expected.iter().zip(arcs) {
            assert_eq!(
                *arc,
                Transition {
                    label,
                    cost,
                    next: 1
                }
            );
        }
        assert_eq!(l.state(1), Some((cost, [].as_slice())));
        assert!(l.state(2).is_none());
    }

    #[test]
    fn d52_chain_and_final_suffix() {
        fixture(
            &[(0, 1, 0, 0.25), (1, 2, 0, 0.5), (2, 3, 2, 1.)],
            &[(3, 0.25)],
            &[(2, 1.75)],
            0.25,
        );
        fixture(
            &[(0, 1, 4, 1.), (1, 2, 0, 0.25)],
            &[(1, 2.), (2, 0.25)],
            &[(4, 1.)],
            0.5,
        );
    }

    #[test]
    fn d52_parallel_cycle_and_tie() {
        fixture(
            &[(0, 1, 0, 2.), (0, 1, 0, 1.), (1, 2, 5, 1.), (0, 2, 3, 3.)],
            &[(2, 0.)],
            &[(5, 2.), (3, 3.)],
            0.,
        );
        fixture(
            &[(0, 1, 0, 0.5), (1, 0, 0, 0.5), (1, 2, 6, 0.), (0, 2, 7, 2.)],
            &[(2, 0.)],
            &[(6, 0.5), (7, 2.)],
            0.,
        );
        fixture(
            &[
                (0, 1, 0, 0.5),
                (1, 2, 7, 0.5),
                (1, 2, 3, 0.5),
                (1, 2, 5, 0.5),
            ],
            &[(2, 0.)],
            &[(5, 1.), (3, 1.), (7, 1.)],
            0.,
        );
    }

    #[test]
    fn improved_edges_keep_position_and_reopen_state() {
        fixture(
            &[
                (0, 1, 0, 5.),
                (0, 2, 0, 0.5),
                (2, 1, 0, 0.5),
                (1, 3, 0, 1.),
                (3, 4, 3, 1.),
                (0, 4, 3, 6.),
                (0, 4, 5, 2.),
            ],
            &[(4, 0.)],
            &[(5, 2.), (3, 3.)],
            0.,
        );
        fixture(
            &[(0, 1, 0, 1.), (0, 1, 0, 1. - 5e-7), (1, 2, 1, 0.)],
            &[(2, 0.)],
            &[(1, 1.)],
            0.,
        );
    }

    #[test]
    fn descending_state_ids_and_rounded_suffix() {
        let l = remove(
            states(
                &[
                    (0, 2, 0, 16777216.),
                    (0, 2, 3, 1.),
                    (2, 1, 0, 1.),
                    (1, 3, 4, 1.),
                    (1, 3, 5, 1.),
                ],
                &[(3, 0.)],
            ),
            4096,
            100,
        )
        .unwrap();
        let (_, arcs) = l.state(0).unwrap();
        assert_eq!(
            arcs,
            [
                Transition {
                    label: 4,
                    cost: 16777218.,
                    next: 2
                },
                Transition {
                    label: 5,
                    cost: 16777218.,
                    next: 2
                },
                Transition {
                    label: 3,
                    cost: 1.,
                    next: 1
                },
            ]
        );
    }

    #[test]
    fn two_retained_states_in_same_component() {
        let lattice = remove(
            states(
                &[
                    (0, 1, 0, 0.25),
                    (0, 1, 2, 1.),
                    (0, 2, 4, 3.),
                    (1, 0, 0, 0.5),
                    (1, 2, 6, 1.),
                    (1, 2, 4, 2.),
                ],
                &[(1, 1.), (2, 0.)],
            ),
            4096,
            100,
        )
        .unwrap();
        let row = |id| {
            let (cost, arcs) = lattice.state(id).unwrap();
            (
                cost,
                arcs.iter()
                    .map(|a| (a.label, a.next, a.cost))
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(row(0), (1.25, vec![(6, 2, 1.25), (4, 2, 2.25), (2, 1, 1.)]));
        assert_eq!(row(1), (1., vec![(2, 1, 1.5), (4, 2, 2.), (6, 2, 1.)]));
        assert_eq!(row(2), (0., vec![]));
    }

    #[test]
    fn zero_cycle_and_final_only_vector() {
        let l = remove(states(&[(0, 1, 0, 0.), (1, 0, 0, 0.)], &[(1, 0.5)]), 78, 10).unwrap();
        assert_eq!(l.counts(), (1, 0));
        let mut buf = [7; 79];
        assert!(l.write(&mut buf[..77]).is_err());
        assert_eq!(buf, [7; 79]);
        assert_eq!(l.write(&mut buf).unwrap(), 78);
        assert_eq!(&buf[66..70], &0.5f32.to_le_bytes());
        assert_eq!(buf[78], 7);
        let empty = Projection::default().remove_epsilon().unwrap();
        assert_eq!(empty.write(&mut []).unwrap(), 0);
    }

    #[test]
    fn output_work_and_cost_limits() {
        let one = || states(&[(0, 1, 3, 1.)], &[(1, 0.)]);
        assert!(remove(one(), 89, 50).is_err());
        assert!(remove(one(), 105, 50).is_err());
        assert!(remove(one(), 106, 0).is_err());
        assert!(remove(one(), 106, 1).is_ok());
        assert!(remove(states(&[(0, 1, 0, -1.)], &[(1, 0.)]), 4096, 50).is_err());
        assert!(
            remove(
                states(&[(0, 1, 0, f32::MAX), (1, 2, 5, f32::MAX)], &[(2, 0.)]),
                4096,
                50
            )
            .is_err()
        );
    }
}
