//! D95. One spare workspace per encoder, confined to its inference thread.
//! The spare owns an Rc of the graph. The graph has no pointer back to this slot.
use super::Network;
use crate::graph::Forward;
use anyhow::{Result, ensure};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Instant,
};

#[derive(Default, serde::Serialize, Debug)]
struct Costs {
    allocated: [usize; 2],
    cleared: usize,
    acquire_ns: u64,
    clear_ns: u64,
    release_ns: u64,
}

#[derive(serde::Serialize, Debug)]
pub struct WorkspaceSample {
    tokens: usize,
    capacity: usize,
    path: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    costs: Option<Costs>,
}

#[derive(Default)]
pub(super) struct Slot {
    spare: Cell<Option<(usize, Box<dyn Forward>)>>,
    reuse: bool,
    profile: bool,
    samples: RefCell<Option<Vec<WorkspaceSample>>>,
}

impl Slot {
    pub(super) fn finish(&mut self, success: bool) -> Vec<WorkspaceSample> {
        if !success {
            self.spare.take();
        }
        self.reuse = false;
        self.profile = false;
        self.samples.get_mut().take().unwrap_or_default()
    }

    pub(super) fn start(&mut self, reuse: bool, profile: bool) {
        self.reuse = reuse;
        self.profile = profile;
        *self.samples.get_mut() = Some(Vec::new());
    }

    pub(super) fn with<T>(
        &self,
        network: &Rc<dyn Network>,
        tokens: usize,
        f: impl FnOnce(&mut dyn Forward) -> Result<T>,
    ) -> Result<T> {
        ensure!(
            (1..=1024).contains(&tokens),
            "invalid text workspace length"
        );
        let capacity = tokens.next_multiple_of(64);
        let mut costs = self.profile.then(Costs::default);
        let start = self.profile.then(Instant::now);
        let prior = if self.reuse { self.spare.take() } else { None };
        let (path, mut session) = match prior {
            Some((size, work)) if size == capacity => ("hit", work),
            other => {
                let path = if !self.reuse {
                    "fresh"
                } else if other.is_some() {
                    "replace"
                } else {
                    "miss"
                };
                drop(other);
                (
                    path,
                    network
                        .clone()
                        .allocate_text(capacity, costs.as_mut().map(|s| &mut s.allocated))?,
                )
            }
        };
        if let (Some(c), Some(t)) = (&mut costs, start) {
            c.acquire_ns = t.elapsed().as_nanos() as u64;
        }
        if path == "hit" {
            let start = self.profile.then(Instant::now);
            let cleared = session.reset_counted();
            if let (Some(c), Some(t)) = (&mut costs, start) {
                c.clear_ns = t.elapsed().as_nanos() as u64;
                c.cleared = cleared;
            }
        }
        // A failed step drops the checked-out workspace. The callback returns
        // only after synchronous completion and finite output validation.
        let result = f(session.as_mut())?;
        let release = self.profile.then(Instant::now);
        if self.reuse {
            self.spare.set(Some((capacity, session)))
        } else {
            drop(session)
        }
        if let (Some(c), Some(t)) = (&mut costs, release) {
            c.release_ns = t.elapsed().as_nanos() as u64;
        }
        if let Some(rows) = self.samples.borrow_mut().as_mut() {
            rows.push(WorkspaceSample {
                tokens,
                capacity,
                path,
                costs,
            });
        }
        Ok(result)
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::{bluemagpie_v2::EncoderWeights, graph::Input};

    #[test]
    #[ignore = "pinned V2 encoder and Metal 4"]
    fn workspace_transitions() -> Result<()> {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../.local/barbet-sft-25f6d3f");
        for tensor in [false, true] {
            let mut model = EncoderWeights::open(&folder)?.metal_mixed_direct(tensor)?;
            let sequence: [(usize, &str); 12] = [
                (63, "miss"),
                (1, "hit"),
                (64, "hit"),
                (13, "hit"),
                (65, "replace"),
                (128, "hit"),
                (66, "hit"),
                (2, "replace"),
                (1024, "replace"),
                (961, "hit"),
                (64, "replace"),
                (31, "hit"),
            ];
            for (i, (n, path)) in sequence.into_iter().enumerate() {
                let ids: Vec<_> = (0..n)
                    .map(|j| ((j * 123 + i * 37) % 100000) as u32)
                    .collect();
                let mut fresh = model
                    .network
                    .allocate(n.next_multiple_of(64), n.next_multiple_of(64))?;
                let (expected, _) = fresh.step(Input::Ids(&ids), 0, false)?;
                drop(fresh);
                model.scratch.start(true, true);
                let (actual, _) = model.states(&ids)?;
                let rows = model.scratch.finish(true);
                assert_eq!(rows.len(), 1);
                let row = &rows[0];
                assert_eq!(
                    (row.tokens, row.path, row.capacity),
                    (n, path, n.next_multiple_of(64))
                );
                let stats = row.costs.as_ref().unwrap();
                if path == "hit" {
                    assert_eq!((stats.allocated, stats.cleared), ([0, 0], 14));
                } else {
                    assert_eq!(stats.allocated[0], 72);
                    assert_eq!((stats.cleared, stats.clear_ns), (0, 0));
                    if row.capacity == 64 {
                        assert_eq!(stats.allocated[1], 13_669_632);
                    }
                }
                assert!(
                    actual
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(expected.iter().map(|x| x.to_bits())),
                    "different result at {n}"
                );
            }
            let ids = vec![17; 13];
            model.scratch.start(true, true);
            let failed = model
                .scratch
                .with::<()>(&model.network, ids.len(), |session| {
                    session.assert_clean();
                    session.step(Input::Ids(&ids), 0, false)?;
                    anyhow::bail!("injected after synchronous step")
                });
            assert_eq!(
                failed.unwrap_err().to_string(),
                "injected after synchronous step"
            );
            assert!(model.scratch.spare.take().is_none());
            assert!(model.scratch.finish(false).is_empty());
            let (reference, _) = model.states(&ids)?;
            for (path, success) in [("miss", true), ("hit", false), ("miss", true)] {
                model.scratch.start(true, false);
                let (x, _) = model.states(&ids)?;
                let rows = model.scratch.finish(success);
                assert_eq!(rows[0].path, path);
                assert!(rows[0].costs.is_none());
                assert!(
                    x.iter()
                        .map(|v| v.to_bits())
                        .eq(reference.iter().map(|v| v.to_bits()))
                );
            }
            eprintln!(
                "tensor={tensor} 12 transitions, capacities 64/128/1024, injection and retry OK"
            );
        }
        Ok(())
    }
}
