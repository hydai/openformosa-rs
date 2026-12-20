//! D118. Run the exact FP32 graph, changing only how the next token is
//! selected and when the next command buffer is encoded.
use super::*;
use anyhow::ensure;
use metal::{
    Metal,
    selection::{Prepared, read_id},
};

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct Policy {
    pub gpu: bool,
    pub ahead: bool,
}

pub(crate) struct Decoder<'a>(Work<'a, Metal>);

#[derive(Default, serde::Serialize)]
pub(crate) struct Stats {
    pub commits: usize,
    pub picks: usize,
    pub prepared: usize,
    pub discarded: usize,
    pub gpu_ms: f64,
    pub encode_ms: f64,
}

impl Graph<Metal> {
    pub(crate) fn selector(&self) -> Result<Decoder<'_>> {
        ensure!(self.mode == Mode::CausalLm, "causal text model required");
        Ok(Decoder(self.workspace(crate::MAX_CONTEXT, 256)?))
    }
}

impl Decoder<'_> {
    fn prepare(&mut self, past: usize, rows: usize, policy: Policy) -> Result<Prepared> {
        // Phase 1: bind only. The ID and rotary inputs are populated later.
        let work = &mut self.0;
        let cmd = work.encode(rows, past > 0, past, true, &[], None)?;
        if policy.gpu {
            cmd.select(&work.logits, &work.projected, &work.ids);
        }
        cmd.prepare()
    }

    pub(crate) fn generate(
        &mut self,
        input: &[f32],
        limit: usize,
        policy: Policy,
        verify: Option<&[f32]>,
        mut emit: impl FnMut(u32) -> bool,
    ) -> Result<Stats> {
        let n = input.len() / HIDDEN;
        ensure!(
            input.len().is_multiple_of(HIDDEN)
                && (2..=self.0.chunk).contains(&n)
                && input.iter().all(|v| v.is_finite())
                && limit > 0
                && limit - 1 <= self.0.capacity - n,
            "invalid selection replay"
        );
        self.0.reset();
        self.0.hidden.write(input);
        let mut stats = Stats::default();
        let mut pending = None;
        let mut past = 0;
        for step in 0..limit {
            let rows = if step == 0 { n } else { 1 };
            let current = match pending.take() {
                Some(cmd) => cmd,
                None => self.prepare(past, rows, policy)?,
            };
            // Phase 2: write only after the preceding command has finished.
            self.0.angles.write(&angles(past, rows));
            past += rows;
            ensure!(step == 0 || current.tensor == 0, "unexpected token tile");
            stats.commits += 1;
            stats.encode_ms += current.encode_ms;
            let (next, gpu_ms) = current.submit(|| {
                if policy.ahead && step + 1 < limit {
                    self.prepare(past, 1, policy).map(Some)
                } else {
                    Ok(None)
                }
            })?;
            stats.gpu_ms += gpu_ms;
            stats.prepared += usize::from(next.is_some());
            pending = next;
            let cpu = if !policy.gpu || verify.is_some() {
                let logits = self.0.logits.read(0..VOCAB);
                ensure!(logits.iter().all(|v| v.is_finite()), "non-finite scores");
                if step == 0
                    && let Some(first) = verify
                {
                    ensure!(
                        logits[..crate::TOKENS]
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(first.iter().map(|x| x.to_bits())),
                        "different first scores"
                    );
                }
                Some(crate::blackbear::select(&logits))
            } else {
                None
            };
            let id = if policy.gpu {
                stats.picks += 1;
                let id = read_id(&self.0.ids)?;
                ensure!(cpu.is_none_or(|value| value == id), "GPU vs CPU winner");
                id
            } else {
                cpu.unwrap()
            };
            if emit(id) || step + 1 == limit {
                if let Some(unused) = pending.take() {
                    stats.discarded += 1;
                    stats.encode_ms += unused.encode_ms;
                }
                break;
            }
            if !policy.gpu {
                self.0.ids.write(&[id as f32]);
            }
        }
        Ok(stats)
    }
}
