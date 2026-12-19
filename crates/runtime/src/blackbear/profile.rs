//! Read the decoder's accumulated counters at existing blocking call boundaries.
use crate::Session;
use anyhow::Result;
use std::time::Instant;

#[derive(Default, Debug, serde::Serialize)]
pub struct EventProfile {
    /// Frontend, acoustic model and bridge, measured on the host.
    pub encoder_ms: f64,
    /// From input construction through reset or prefix validation to the first greedy choice.
    pub first_id_ms: f64,
    /// Includes every call below, input construction, selection and text decoding.
    pub decoder_ms: f64,
    /// One multimodal prefill followed by zero or more single-token calls.
    pub calls: Vec<DecoderCall>,
    // Test-only snapshot of the actual decoder input. Never write embeddings to disk.
    #[cfg(test)]
    #[serde(skip)]
    pub(super) input: Vec<f32>,
}

#[derive(Debug, serde::Serialize)]
pub struct DecoderCall {
    /// Rows actually evaluated, excluding any reused prefix.
    pub rows: usize,
    pub wall_ms: f64,
    pub encode_ms: f64,
    /// Commit through completion on the host. Overlaps GPU execution.
    pub wait_ms: f64,
    pub gpu_ms: f64,
}

pub(super) fn measure_call(
    work: &mut Session<'_>,
    profile: Option<&mut EventProfile>,
    run: impl FnOnce(&mut Session<'_>) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let Some(profile) = profile else {
        return run(work);
    };
    let position = work.position();
    let before = work.timing();
    let start = Instant::now();
    let logits = run(work)?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000.;
    let after = work.timing();
    profile.calls.push(DecoderCall {
        rows: work.position() - position,
        wall_ms,
        encode_ms: after.encode_ms - before.encode_ms,
        wait_ms: after.wait_ms - before.wait_ms,
        gpu_ms: after.gpu_ms - before.gpu_ms,
    });
    Ok(logits)
}
