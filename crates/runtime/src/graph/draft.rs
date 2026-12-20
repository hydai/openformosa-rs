//! Test-only causal multi-row verification. One pending block at most.
//! KV rows beyond the cursor are never visible after a rejection.
use super::*;
use anyhow::ensure;
use metal::Metal;

pub(super) fn copy_state<B>(
    cmd: &impl Encoder<B>,
    layers: &[Cache<B>],
    backup: &prefix::Prefix<B>,
    restore: bool,
) {
    for (i, layer) in layers.iter().enumerate() {
        if let Cache::Mamba { conv, ssm } = layer {
            let (c, s) = &backup.states[i / 4];
            for (active, saved, count) in [(conv, c, 3328 * 4), (ssm, s, 3072 * 64)] {
                let buffers = if restore {
                    [active, saved]
                } else {
                    [saved, active]
                };
                cmd.op(Op::Copy { offset: 0, count }, &buffers);
            }
        }
    }
}

pub(crate) struct Decoder<'a> {
    work: Work<'a, Metal>,
    backup: prefix::Prefix<metal::Buffer>,
    past: usize,
}

impl Graph<Metal> {
    pub(crate) fn verifier(&self) -> Result<Decoder<'_>> {
        ensure!(self.mode == Mode::CausalLm, "expected language model");
        let mut work = self.workspace(crate::MAX_CONTEXT, 256)?;
        work.logits = self.engine.zeros(8 * VOCAB)?;
        Ok(Decoder {
            work,
            backup: prefix::Prefix::new(&self.engine)?,
            past: 0,
        })
    }
}

impl Decoder<'_> {
    pub(crate) fn states(&self) -> Vec<Vec<u32>> {
        self.work.state_bits(self.past, false)
    }

    pub(crate) fn prefill(&mut self, input: &[f32]) -> Result<(Vec<f32>, Timing)> {
        let rows = input.len() / HIDDEN;
        ensure!(
            input.len().is_multiple_of(HIDDEN)
                && (2..=self.work.chunk).contains(&rows)
                && input.iter().all(|v| v.is_finite()),
            "invalid prefill"
        );
        self.work.reset();
        self.past = rows;
        let (scores, t) = self.work.step(Input::Embeddings(input), 0, true)?;
        ensure!(
            t.tensor_dispatches == 210
                && t.int8_mlp_calls == 0
                && scores.iter().all(|v| v.is_finite()),
            "unexpected verification prefill"
        );
        Ok((scores, t))
    }

    pub(crate) fn step(&mut self, id: u32) -> Result<(u32, Timing)> {
        ensure!(
            self.past < self.work.capacity && (id as usize) < crate::TOKENS,
            "invalid ID or position"
        );
        let (scores, t) = self.work.step(Input::Ids(&[id]), self.past, true)?;
        ensure!(
            t.int8_mlp_calls == 87
                && t.int8_token_dispatches == 469
                && scores.iter().all(|v| v.is_finite()),
            "invalid single step"
        );
        self.past += 1;
        Ok((crate::blackbear::select(&scores), t))
    }

    // The caller has already checked the first input against prefill. Row i
    // predicts input i+1. Only a completely verified block advances the cursor.
    pub(crate) fn verify(&mut self, ids: &[u32]) -> Result<(Option<u32>, Timing, Option<Timing>)> {
        let rows = ids.len();
        ensure!(
            (2..=8).contains(&rows)
                && self.past > 0
                && self.past + rows <= self.work.capacity
                && ids
                    .iter()
                    .all(|&id| (id as usize) < crate::TOKENS && id != crate::EOS),
            "invalid verification block"
        );
        let work = &mut self.work;
        work.ids
            .write(&ids.iter().map(|&id| id as f32).collect::<Vec<_>>());
        work.angles.write(&angles(self.past, rows));
        let cmd = work.encode(rows, true, self.past, true, &[], Some(&self.backup))?;
        let t = cmd.finish()?;
        // The token path starts after embedding and the 14 state copies.
        ensure!(
            t.tensor_dispatches == 0 && t.int8_mlp_calls == 87 && t.int8_token_dispatches == 468,
            "unexpected verification dispatches"
        );
        let logits = work.logits.read(0..rows * VOCAB);
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite verification scores"
        );
        let mut choices = logits
            .as_chunks::<VOCAB>()
            .0
            .iter()
            .map(|row| crate::blackbear::select(row));
        for &proposed in &ids[1..] {
            if choices.next() != Some(proposed) {
                let cmd = work.model.engine.begin()?;
                copy_state(&cmd, &work.layers, &self.backup, true);
                return Ok((None, t, Some(cmd.finish()?)));
            }
        }
        self.past += rows;
        Ok((choices.next(), t, None))
    }
}
