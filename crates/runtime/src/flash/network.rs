//! One stride-2 input convolution, four conditioned encoder blocks, CTC.
//! CPU and Metal use the same validated graph, masking and session storage.
use super::{
    CLASSES, Features, argmax,
    frontend::CAPACITY,
    ops::FlashOp,
    stack::{Projection, Stage, project},
    weights::{LANGS, Weights},
};
use crate::ops::{Encoder, Engine, Op, Storage, Timing};
use anyhow::{Context, Result, ensure};
use std::{cell::RefCell, collections::HashMap, rc::Rc};

const MAX_ROWS: usize = CAPACITY / 320;

pub(super) trait Network {
    fn start(&self, language: &str) -> Result<Box<dyn Forward + '_>>;
}
pub(super) trait Forward {
    // Only copy uncommitted rows back to the host.
    fn encode_from(&mut self, features: &Features, first: usize) -> Result<(Vec<f32>, Timing)>;
    fn frame_ids(&mut self, features: &Features, first: usize) -> Result<(Vec<u32>, Timing)> {
        let (scores, time) = self.encode_from(features, first)?;
        host_ids(scores, time)
    }
}

fn host_ids(scores: Vec<f32>, time: Timing) -> Result<(Vec<u32>, Timing)> {
    let (rows, tail) = scores.as_chunks::<CLASSES>();
    ensure!(tail.is_empty(), "invalid Flash logit count");
    Ok((rows.iter().map(argmax).collect(), time))
}

fn validate_indices(values: &[f32]) -> Result<()> {
    ensure!(
        values
            .iter()
            .all(|v| (0.0..CLASSES as f32).contains(v) && v.fract() == 0.),
        "non-finite Flash logits or invalid class ID"
    );
    Ok(())
}

pub(super) struct Graph<E: Engine> {
    engine: E,
    weights: HashMap<String, E::Buffer>,
    lengths: HashMap<String, usize>,
    cache: Option<Cache<E::Buffer>>,
    gpu_argmax: bool,
}
impl<E: Engine> Graph<E> {
    pub(super) fn new(engine: E, weights: &Weights) -> Result<Self> {
        Self::configured(engine, weights, false, false)
    }

    pub(super) fn configured(
        engine: E,
        weights: &Weights,
        reuse: bool,
        gpu_argmax: bool,
    ) -> Result<Self> {
        let mut tensors = HashMap::new();
        for (key, mut tensor) in weights.tensors() {
            ensure!(
                tensor.iter().all(|v| v.is_finite()),
                "{key}: non-finite Flash weight"
            );
            if key.starts_with("prompt.") {
                tensor.resize((tensor.len() / 384).next_multiple_of(16) * 384, 0.);
            }
            tensors.insert(key.to_owned(), engine.upload(tensor)?);
        }
        let lengths = LANGS
            .iter()
            .map(|l| (l.to_string(), weights.prompt_rows(l)))
            .collect();
        Ok(Self {
            engine,
            weights: tensors,
            lengths,
            gpu_argmax,
            cache: reuse.then(|| Cache {
                prompts: RefCell::new(HashMap::new()),
                idle: RefCell::new(None),
            }),
        })
    }
}

// The six supported language prompts are tiny compared with the acoustic
// scratch space. Keep only one idle buffer set, regardless of language.
struct Cache<B> {
    prompts: RefCell<HashMap<String, Rc<Projection<B>>>>,
    idle: RefCell<Option<Scratch<B>>>,
}

struct Scratch<B> {
    capacity: usize,
    stage: Stage<B>,
    logits: B,
    ids: Option<B>,
}

struct Workspace<'a, E: Engine> {
    model: &'a Graph<E>,
    projection: Rc<Projection<E::Buffer>>,
    scratch: Option<Scratch<E::Buffer>>,
}

impl<E: Engine> Drop for Workspace<'_, E> {
    fn drop(&mut self) {
        if let (Some(cache), Some(buffers)) = (&self.model.cache, self.scratch.take()) {
            let mut idle = cache.idle.borrow_mut();
            if idle
                .as_ref()
                .is_none_or(|old| old.capacity < buffers.capacity)
            {
                *idle = Some(buffers);
            }
        }
    }
}

impl<E: Engine> Graph<E> {
    fn allocate(
        &self,
        projection: &Rc<Projection<E::Buffer>>,
        capacity: usize,
    ) -> Result<Scratch<E::Buffer>> {
        Ok(Scratch {
            capacity,
            stage: Stage::allocate(&self.engine, projection.clone(), capacity, false)?,
            logits: self.engine.zeros(capacity * CLASSES)?,
            ids: self
                .gpu_argmax
                .then(|| self.engine.zeros(capacity))
                .transpose()?,
        })
    }

    fn workspace(&self, language: &str) -> Result<Workspace<'_, E>> {
        let Some(&tokens) = self.lengths.get(language) else {
            anyhow::bail!("unsupported language {language}")
        };
        let project = || {
            let input = &self.weights[&format!("prompt.{language}")];
            Projection::new(&self.engine, &self.weights, input, tokens, 0).map(Rc::new)
        };
        let (projection, scratch) = if let Some(cache) = &self.cache {
            let mut prompts = cache.prompts.borrow_mut();
            let projection = if let Some(found) = prompts.get(language) {
                found.clone()
            } else {
                let new = project()?;
                prompts.insert(language.to_owned(), new.clone());
                new
            };
            let mut scratch = cache.idle.take();
            if let Some(buffers) = &mut scratch {
                buffers.stage.bind_flash(projection.clone());
            }
            (projection, scratch)
        } else {
            let projection = project()?;
            let scratch = self.allocate(&projection, MAX_ROWS)?;
            (projection, Some(scratch))
        };
        Ok(Workspace {
            model: self,
            projection,
            scratch,
        })
    }
}

impl<E: Engine> Network for Graph<E> {
    fn start(&self, language: &str) -> Result<Box<dyn Forward + '_>> {
        Ok(Box::new(self.workspace(language)?))
    }
}

// Six 640 ms chunks fit without growing. Grow geometrically up to the
// original 17.92 s limit, without changing the row count used by the kernels.
fn capacity(current: usize, padded: usize) -> usize {
    padded.max(192).max(current * 2).min(MAX_ROWS)
}

impl<E: Engine> Forward for Workspace<'_, E> {
    fn encode_from(&mut self, features: &Features, first: usize) -> Result<(Vec<f32>, Timing)> {
        self.run(features, first, false)
    }

    fn frame_ids(&mut self, features: &Features, first: usize) -> Result<(Vec<u32>, Timing)> {
        let reduce = self.model.gpu_argmax;
        let (values, time) = self.run(features, first, reduce)?;
        if reduce {
            Ok((values.into_iter().map(|v| v as u32).collect(), time))
        } else {
            host_ids(values, time)
        }
    }
}

impl<E: Engine> Workspace<'_, E> {
    fn run(
        &mut self,
        features: &Features,
        first: usize,
        reduce: bool,
    ) -> Result<(Vec<f32>, Timing)> {
        let frames: Vec<_> = features.encoder_frames().collect();
        let rows = frames.len();
        ensure!(
            first <= rows
                && rows > 0
                && rows <= MAX_ROWS
                && features.mel.len() == features.frames.len() * 128,
            "invalid Flash input"
        );
        let padded = rows.next_multiple_of(16);

        // A failed batch must not return potentially incomplete buffers to the pool.
        let mut buffers = match self.scratch.take() {
            Some(b) if b.capacity >= padded => b,
            previous => {
                let current = previous.map_or(0, |b| b.capacity);
                self.model
                    .allocate(&self.projection, capacity(current, padded))?
            }
        };
        let cmd = self.model.engine.begin()?;
        let w = &self.model.weights;
        let h = buffers.stage.run(&cmd, w, &features.mel, &frames, 0)?;
        project(
            &cmd,
            &buffers.logits,
            h,
            &w["ctc.weight"],
            [padded, 640, CLASSES],
        );
        let bias = &w["ctc.bias"];
        let (output, range) = if reduce {
            let ids = buffers
                .ids
                .as_ref()
                .context("missing compact Flash output")?;
            if rows > first {
                cmd.op(
                    Op::Flash(FlashOp::Greedy {
                        first,
                        rows: rows - first,
                    }),
                    &[ids, &buffers.logits, bias],
                );
            }
            (ids, 0..rows - first)
        } else {
            cmd.op(
                Op::Flash(FlashOp::Bias {
                    rows,
                    width: CLASSES,
                    silu: false,
                }),
                &[&buffers.logits, bias],
            );
            (&buffers.logits, first * CLASSES..rows * CLASSES)
        };
        let timing = cmd.finish()?;
        let values = output.read(range);
        if reduce {
            validate_indices(&values)?;
        } else {
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "non-finite Flash logits"
            );
        }
        self.scratch = Some(buffers);
        Ok((values, timing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_covers_every_padded_prefix_without_lowering_limit() {
        let mut current = 0;
        for n in 1..=MAX_ROWS {
            let padded = n.next_multiple_of(16);
            if padded > current {
                current = capacity(current, padded);
            }
            assert!(current.is_multiple_of(16) && (padded..=MAX_ROWS).contains(&current));
        }
        assert_eq!(current, MAX_ROWS);
        assert_eq!(capacity(0, MAX_ROWS), MAX_ROWS);
    }

    #[test]
    fn reject_corrupt_and_nonfinite_ids() {
        assert!(validate_indices(&[0., 8191.]).is_ok());
        for bad in [-1., 0.5, 8192., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate_indices(&[0., bad]).is_err());
        }
    }

    fn greedy(engine: impl Engine) -> Result<()> {
        // The first and last input rows are outside the requested interval.
        let mut scores = vec![0.; 9 * CLASSES];
        scores[0] = f32::NAN;
        scores[8 * CLASSES] = f32::INFINITY;
        scores[CLASSES + 31] = 5.;
        scores[CLASSES + 32] = 5.;
        scores[CLASSES + 63] = 5.;
        scores[2 * CLASSES + CLASSES - 1] = 8.;
        scores[3 * CLASSES..4 * CLASSES].fill(-9.);
        scores[4 * CLASSES + 11] = f32::NAN;
        scores[5 * CLASSES + 99] = f32::NEG_INFINITY;
        scores[6 * CLASSES + 91] = f32::INFINITY;
        scores[7 * CLASSES + 100] = 9.;
        let mut bias = vec![0.; CLASSES];
        bias[13] = 1.;
        let x = engine.upload(scores)?;
        let bias = engine.upload(bias)?;
        let out = engine.zeros(7)?;
        let cmd = engine.begin()?;
        cmd.op(
            Op::Flash(FlashOp::Greedy { first: 1, rows: 7 }),
            &[&out, &x, &bias],
        );
        cmd.finish()?;
        let raw = out.read(0..7);
        assert_eq!(raw, [31., 8191., 13., -1., -1., -1., 100.]);
        assert!(validate_indices(&raw).is_err());
        Ok(())
    }

    #[test]
    fn compact_greedy_contract() -> Result<()> {
        greedy(crate::ops::cpu::Cpu)
    }

    #[test]
    #[cfg(target_os = "macos")]
    #[ignore = "requires Metal"]
    fn metal_greedy_contract() -> Result<()> {
        greedy(crate::ops::metal::Metal::flash(false)?)
    }

    #[test]
    #[cfg(target_os = "macos")]
    #[ignore = "requires synthetic Flash weights and Metal"]
    fn independent_leases_and_prompt_rebinding() -> Result<()> {
        use crate::flash::tests::{dir, fixture, signal};
        let weights = Weights::synthetic(&dir(), &fixture()["state_sha256"])?;
        let model = Graph::configured(
            crate::ops::metal::Metal::flash(false)?,
            &weights,
            true,
            true,
        )?;
        let cache = model.cache.as_ref().unwrap();
        let mut a = model.workspace("zh")?;
        let mut b = model.workspace("zh")?;
        assert!(Rc::ptr_eq(&a.projection, &b.projection));
        let front = super::super::Frontend::default();
        let x = front.extract(&signal(20480))?;
        let y = front.extract(&signal(40960))?;
        let ids = a.frame_ids(&x, 0)?.0;
        b.frame_ids(&y, 0)?;
        assert_eq!(a.frame_ids(&x, 0)?.0, ids);
        assert!(cache.idle.borrow().is_none());
        let borrowed = b.projection.clone();
        drop(b);
        assert!(cache.idle.borrow().is_some());
        let mut c = model.workspace("nan")?;
        assert!(!Rc::ptr_eq(&c.projection, &borrowed));
        assert!(cache.idle.borrow().is_none());
        let nan = c.frame_ids(&x, 0)?.0;
        let mut other = model.workspace("nan")?;
        assert_eq!(nan, other.frame_ids(&x, 0)?.0);
        drop(c);
        let mut fresh = model.workspace("zh")?;
        assert!(Rc::ptr_eq(&borrowed, &fresh.projection));
        assert_eq!(fresh.frame_ids(&x, 0)?.0, ids);
        assert_eq!(cache.prompts.borrow().len(), 2);
        assert!(model.workspace("bad").is_err());
        Ok(())
    }
}
