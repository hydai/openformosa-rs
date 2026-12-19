//! D118. A prepared command has no running work. Submitting one always
//! waits for it before returning, including error and unwind paths.
use super::*;
use crate::{TOKENS, VOCAB};

pub(crate) struct Prepared {
    batch: Handle<dyn MTLCommandBuffer>,
    pub encode_ms: f64,
    pub tensor: usize,
}

impl Metal {
    pub(crate) fn selection(tensor: bool) -> Result<Self> {
        Self::compile(tensor, false, false, Some(Program::BlackBearSelection))
    }
}

impl Commands<'_> {
    pub(crate) fn select(&self, scores: &Buffer, scratch: &Buffer, id: &Buffer) {
        const GROUPS: usize = VOCAB / 128;
        const {
            assert!(VOCAB.is_multiple_of(128) && TOKENS <= VOCAB && VOCAB < (1 << 24));
        }
        assert!(
            scores.0.length() >= VOCAB * 4
                && scratch.0.length() >= GROUPS * 8
                && id.0.length() >= 4
        );
        let p = [GROUPS, TOKENS, 0, 0];
        self.dispatch("bb_scores", p, GROUPS * 32, &[scratch, scores]);
        self.dispatch("bb_select", p, 32, &[id, scratch]);
    }

    pub(crate) fn prepare(self) -> Result<Prepared> {
        let Encoding::Normal(encoder) = self.encoding else {
            anyhow::bail!("no stage counters during overlap");
        };
        encoder.endEncoding();
        ensure!(
            self.prefetch_calls.get() == 0
                && self.int8_mlp_calls.get() == 0
                && self.split_attention_calls.get() == 0,
            "unexpected dispatch"
        );
        Ok(Prepared {
            batch: self.batch,
            encode_ms: self.start.elapsed().as_secs_f64() * 1e3,
            tensor: self.tensor_dispatches.get(),
        })
    }
}

struct InFlight<'a>(&'a Handle<dyn MTLCommandBuffer>);
impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.waitUntilCompleted();
    }
}

impl Prepared {
    // The closure may bind the next command's buffers, but must never read
    // or modify shared contents. The next command is not submitted here.
    pub(crate) fn submit<T>(self, prepare: impl FnOnce() -> Result<T>) -> Result<(T, f64)> {
        self.batch.commit();
        let guard = InFlight(&self.batch);
        let next = prepare();
        drop(guard);
        ensure!(
            self.batch.status() == MTLCommandBufferStatus::Completed,
            "Metal selection failed: {:?}",
            self.batch.error()
        );
        let gpu_ms = (self.batch.GPUEndTime() - self.batch.GPUStartTime()) * 1e3;
        Ok((next?, gpu_ms))
    }
}

pub(crate) fn read_id(buf: &Buffer) -> Result<u32> {
    let value = buf.read(0..1)[0];
    ensure!(
        value >= 0. && value < TOKENS as f32 && value.fract() == 0.,
        "non-finite logits or invalid Metal token ID"
    );
    Ok(value as u32)
}

#[test]
#[ignore = "Apple Metal"]
fn scores() -> Result<()> {
    let device = Metal::selection(false)?;
    let scratch = device.zeros(2 * VOCAB.div_ceil(128))?;
    let id = device.zeros(1)?;
    let mut scores = device.zeros(VOCAB)?;
    let mut choose = |values: &[f32]| -> Result<Option<u32>> {
        scores.write(values);
        let cmd = device.begin()?;
        cmd.select(&scores, &scratch, &id);
        cmd.prepare()?.submit(|| Ok(()))?;
        Ok(read_id(&id).ok())
    };
    let mut values = vec![-3.0; VOCAB];
    values[TOKENS..].fill(100.);
    ensure!(choose(&values)? == Some(0), "padded winner");
    for j in [TOKENS - 1, crate::EOS as usize, 4098, 129, 128, 127, 31, 0] {
        values[j] = 1.;
        ensure!(choose(&values)? == Some(j as u32), "tie at {j}");
    }
    for i in [0, TOKENS - 1, TOKENS, VOCAB - 1] {
        let saved = values[i];
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            values[i] = bad;
            ensure!(choose(&values)?.is_none(), "missed nonfinite at {i}");
        }
        values[i] = saved;
    }
    // Exercise the error path while the GPU still owns the shared buffers.
    values.fill(-1.);
    values[crate::EOS as usize] = -0.;
    values[TOKENS - 1] = 0.;
    scores.write(&values);
    let cmd = device.begin()?;
    cmd.select(&scores, &scratch, &id);
    let current = cmd.prepare()?;
    let batch = current.batch.clone();
    let error = current
        .submit::<()>(|| anyhow::bail!("cancel next"))
        .unwrap_err();
    ensure!(
        error.to_string() == "cancel next"
            && batch.status() == MTLCommandBufferStatus::Completed
            && read_id(&id)? == crate::EOS,
        "unfinished command or incorrect tied score"
    );
    Ok(())
}
