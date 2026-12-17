//! D94 only. Mixed text commands remain on the request thread, including
//! when voice synthesis overlaps. Never retain resource addresses in a receipt.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{cell::RefCell, collections::HashSet};

#[derive(Clone, Copy, Default, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Layout {
    #[default]
    Individual,
    Layer,
}

#[derive(Default)]
pub(crate) struct Counts {
    pub dispatches: usize,
    pub bindings: usize,
    pub matrices: HashSet<usize>,
    pub resources: HashSet<usize>,
    pub matrix_resources: HashSet<usize>,
    pub nonzero: HashSet<usize>,
}

#[derive(Serialize, Debug)]
pub struct Totals {
    dispatches: usize,
    bindings: usize,
    matrices: usize,
    resources: usize,
    matrix_resources: usize,
    nonzero: usize,
}

struct Session {
    layout: Layout,
    commands: usize,
    audit: Option<Vec<Totals>>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Session>> = const { RefCell::new(None) };
}

struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        ACTIVE.set(None);
    }
}

pub fn run<T>(
    layout: Layout,
    audit: bool,
    f: impl FnOnce() -> Result<T>,
) -> Result<(T, usize, Option<Vec<Totals>>)> {
    ACTIVE.with_borrow_mut(|slot| {
        ensure!(slot.is_none(), "nested text probe");
        *slot = Some(Session {
            layout,
            commands: 0,
            audit: audit.then(Vec::new),
        });
        Ok::<_, anyhow::Error>(())
    })?;
    let _guard = Guard;
    let result = f()?;
    let state = ACTIVE.take().expect("missing text probe");
    ensure!(state.commands > 0, "no mixed text commands");
    Ok((result, state.commands, state.audit))
}

pub(crate) struct Command {
    pub layout: Layout,
    pub counts: Option<RefCell<Counts>>,
}

impl Command {
    pub fn begin() -> Option<Self> {
        ACTIVE.with_borrow(|slot| {
            slot.as_ref().map(|s| Self {
                layout: s.layout,
                counts: s.audit.as_ref().map(|_| RefCell::default()),
            })
        })
    }
    pub fn finish(self) {
        ACTIVE.with_borrow_mut(|slot| {
            let state = slot.as_mut().expect("missing text probe");
            assert_eq!(state.layout, self.layout);
            state.commands += 1;
            if let Some(counts) = self.counts {
                let c = counts.into_inner();
                state.audit.as_mut().unwrap().push(Totals {
                    dispatches: c.dispatches,
                    bindings: c.bindings,
                    matrices: c.matrices.len(),
                    resources: c.resources.len(),
                    matrix_resources: c.matrix_resources.len(),
                    nonzero: c.nonzero.len(),
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_scope_and_errors() -> Result<()> {
        assert!(run(Layout::Layer, false, || Ok(())).is_err());
        assert!(
            run::<()>(Layout::Layer, false, || anyhow::bail!("failed"))
                .is_err_and(|e| e.to_string() == "failed")
        );
        assert!(Command::begin().is_none());
        let (_, n, audit) = run(Layout::Individual, true, || {
            assert!(run(Layout::Layer, true, || Ok(())).is_err());
            let cmd = Command::begin().unwrap();
            assert_eq!(cmd.layout, Layout::Individual);
            cmd.finish();
            Ok(())
        })?;
        assert_eq!(n, 1);
        assert_eq!(audit.unwrap().len(), 1);
        assert!(Command::begin().is_none());
        Ok(())
    }
}
