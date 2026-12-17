//! Continuous greedy decoding. Only projection rows are packed. Each slot
//! always owns its KV, recurrent state and position, even when a neighbor exits.
use super::*;
use anyhow::{Context, ensure};

pub trait DecodeBatch {
    /// Prefill a free slot, returning the first predicted token (possibly EOS).
    fn start(&mut self, slot: usize, prompt: &[u32], limit: usize) -> Result<u32>;
    /// Produce one token per selected slot, in caller order. Discard the batch on a device error.
    fn advance(&mut self, slots: &[usize]) -> Result<Vec<u32>>;
    /// Release all state of a completed or cancelled request.
    fn remove(&mut self, slot: usize);
}

pub(super) struct Lane<'m, E: Engine> {
    pub work: Work<'m, E>,
    pub position: usize,
    next: u32,
}

impl<E: Engine> Lane<'_, E> {
    pub fn attend(
        &self,
        cmd: &impl Encoder<E::Buffer>,
        layer: usize,
        row: usize,
        qkv: [&E::Buffer; 3],
        output: &E::Buffer,
    ) {
        let [q, k, v] = qkv;
        let Cache::Attention { key, value } = &self.work.layers[layer] else {
            unreachable!()
        };
        let past = self.position;
        for (src, dst) in [(k, key), (v, value)] {
            cmd.op(
                Op::CopyRange {
                    src: row * 256,
                    dst: past * 256,
                    count: 256,
                },
                &[dst, src],
            );
        }
        let w = &self.work;
        cmd.op(
            Op::Copy {
                offset: row * 2048,
                count: 2048,
            },
            &[&w.gate, q],
        );
        cmd.op(
            Op::Attention { rows: 1, past },
            &[&w.up, &w.gate, key, value, &w.projected],
        );
        cmd.op(
            Op::CopyRange {
                src: 0,
                dst: row * 2048,
                count: 2048,
            },
            &[output, &w.up],
        );
    }
}

struct Batch<'m, E: Engine> {
    shared: Work<'m, E>,
    slots: Vec<Option<Lane<'m, E>>>,
}

pub(super) fn create<E: Engine>(
    model: &Graph<E>,
    width: usize,
) -> Result<Box<dyn DecodeBatch + '_>> {
    ensure!(
        model.mode == Mode::CausalLm && (2..=4).contains(&width),
        "expected 2..=4 Barbet slots"
    );
    let mut shared = model.workspace(width, width)?;
    shared.logits = model.engine.zeros(width * VOCAB)?;
    Ok(Box::new(Batch {
        shared,
        slots: (0..width).map(|_| None).collect(),
    }))
}

fn select(logits: &[f32]) -> Result<u32> {
    ensure!(
        logits.iter().all(|x| x.is_finite()),
        "non-finite batch logits"
    );
    crate::greedy(logits)
}

fn pool<T>(run: impl FnOnce() -> Result<T>) -> Result<T> {
    #[cfg(target_os = "macos")]
    {
        objc2::rc::autoreleasepool(|_| run())
    }
    #[cfg(not(target_os = "macos"))]
    run()
}

impl<E: Engine> DecodeBatch for Batch<'_, E> {
    fn start(&mut self, slot: usize, prompt: &[u32], limit: usize) -> Result<u32> {
        ensure!(
            self.slots.get(slot).is_some_and(Option::is_none),
            "slot unavailable"
        );
        ensure!(
            !prompt.is_empty() && limit > 0 && prompt.iter().all(|&t| (t as usize) < crate::TOKENS),
            "invalid batch prompt or limit"
        );
        let capacity = prompt
            .len()
            .checked_add(limit - 1)
            .context("capacity overflow")?;
        let chunk = capacity.min(256);
        crate::session_bytes(capacity, chunk)?;
        let mut work = self.shared.model.workspace(capacity, chunk)?;
        let mut position = 0;
        let mut next = crate::EOS;
        for ids in prompt.chunks(chunk) {
            let end = position + ids.len();
            let last = end == prompt.len();
            let (logits, _) = pool(|| work.step(Input::Ids(ids), position, last))?;
            if last {
                next = select(&logits)?
            }
            position = end;
        }
        self.slots[slot] = Some(Lane {
            work,
            position,
            next,
        });
        Ok(next)
    }

    fn advance(&mut self, slots: &[usize]) -> Result<Vec<u32>> {
        ensure!(
            !slots.is_empty() && slots.len() <= self.slots.len(),
            "invalid batch width"
        );
        let mut lanes = Vec::with_capacity(slots.len());
        let mut ids = Vec::with_capacity(slots.len());
        for (index, &i) in slots.iter().enumerate() {
            let lane = self
                .slots
                .get(i)
                .and_then(Option::as_ref)
                .context("empty slot")?;
            ensure!(
                !slots[..index].contains(&i)
                    && lane.position < lane.work.capacity
                    && lane.next != crate::EOS,
                "duplicate or finished slot"
            );
            ids.push(lane.next);
            lanes.push(lane);
        }
        let (logits, _) = if slots.len() == 1 {
            let lane = self.slots[slots[0]].as_mut().unwrap();
            pool(|| lane.work.step(Input::Ids(&ids), lane.position, true))?
        } else {
            pool(|| self.shared.run(Input::Ids(&ids), 0, true, None, &lanes))?
        };
        let tokens: Vec<_> = logits
            .chunks_exact(VOCAB)
            .map(select)
            .collect::<Result<_>>()?;
        for (&i, &token) in slots.iter().zip(&tokens) {
            let lane = self.slots[i].as_mut().unwrap();
            lane.next = token;
            lane.position += 1;
        }
        Ok(tokens)
    }

    fn remove(&mut self, slot: usize) {
        if let Some(entry) = self.slots.get_mut(slot) {
            *entry = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Model, tests::snapshot};

    fn compare(model: Model) -> Result<()> {
        let mut batch = model.decode_batch(4)?;
        assert!(model.decode_batch(1).is_err());
        assert!(model.decode_batch(5).is_err());
        assert!(batch.advance(&[]).is_err());
        assert!(batch.start(0, &[crate::TOKENS as u32], 2).is_err());
        assert!(batch.start(0, &[1], usize::MAX).is_err());
        batch.start(0, &[1], 1)?;
        assert!(batch.advance(&[0]).is_err());
        batch.remove(0);
        assert!(batch.advance(&[0]).is_err());
        let mut widths = [false; 5];
        let mut reference = [const { Vec::new() }; 4];
        let mut generated = [const { Vec::new() }; 4];
        let long = "搭上開往花蓮的火車，窗外的".repeat(40);
        assert!(model.artifact.prompt(&long, false)?.len() > 256);
        let prompts = [
            "搭上開往花蓮的火車，窗外的",
            "早安，",
            "台北的天氣",
            "Traveling by train",
            &long,
        ];
        for tick in 0..8 {
            for (i, start, prompt, count) in [
                (0, 0, 0, 8),
                (1, 0, 1, 3),
                (2, 0, 2, 6),
                (3, 0, 3, 5),
                (1, 3, 4, 4),
            ] {
                if start != tick {
                    continue;
                }
                let input = model.artifact.prompt(prompts[prompt], false)?;
                reference[i] = model
                    .session(input.len() + count - 1, 256)?
                    .generate(&input, count)?;
                let first = batch.start(i, &input, count)?;
                assert!(batch.start(i, &input, count).is_err());
                generated[i] = vec![first];
            }
            let mut indices = Vec::new();
            for i in [2, 0, 3, 1] {
                if generated[i].is_empty() {
                    continue;
                }
                assert_eq!(
                    generated[i],
                    reference[i][..generated[i].len()],
                    "slot {i} at tick {tick}"
                );
                if generated[i].len() == reference[i].len() {
                    batch.remove(i);
                    generated[i].clear();
                } else {
                    indices.push(i);
                }
            }
            if indices.is_empty() {
                break;
            }
            widths[indices.len()] = true;
            assert!(batch.advance(&[indices[0], indices[0]]).is_err());
            let next = batch.advance(&indices)?;
            for (i, t) in indices.into_iter().zip(next) {
                generated[i].push(t);
            }
        }
        assert!(generated.iter().all(Vec::is_empty));
        assert_eq!(widths, [false, true, true, true, true]);
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Barbet snapshot"]
    fn cpu_packed_decode() -> Result<()> {
        compare(Model::cpu(Artifact::open(&snapshot())?)?)
    }

    #[test]
    #[ignore = "requires Metal and the pinned Barbet snapshot"]
    fn metal_packed_decode() -> Result<()> {
        compare(Model::metal(
            Artifact::open(&snapshot())?,
            false,
            Default::default(),
        )?)
    }
}
