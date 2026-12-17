//! Optional wall intervals for the native planning pass. No user text,
//! token IDs, hidden states or speaker embeddings enter the receipt.
use crate::Timing;
pub use crate::ops::{CommandWindow, Scheduling};
use serde::Serialize;
use std::time::Instant;

#[derive(Default, Serialize)]
pub struct PlanProfile {
    pub normalize_ms: f64,
    pub voice_start_ms: f64,
    pub numbers_ms: f64,
    pub number_cache_hits: usize,
    pub number_encodes: usize,
    /// Included in numbers_ms. A later chunk may take these states.
    pub number_text_ms: f64,
    pub number_gpu_ms: f64,
    pub split_ms: f64,
    pub chunks: Vec<ChunkProfile>,
    pub layout_ms: f64,
}

#[derive(Default, Serialize)]
pub struct ChunkProfile {
    pub reading_ms: f64,
    /// Time on the caller, including a possible join. Background work
    /// overlaps earlier stages and must never be added to these intervals.
    pub voice_ms: f64,
    pub background_voice_ms: f64,
    pub align_ms: f64,
    pub text_ms: f64,
    pub text_source: &'static str,
    pub tokens: usize,
    /// GPU execution overlaps the wait, both included in text_ms.
    pub text_command: Timing,
    /// If present, text_command/text_window report only the second submission.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) first_layer: Option<crate::graph::FirstLayer>,
    /// Present only when this chunk submitted a new Barbet command.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_window: Option<CommandWindow>,
    pub predict_ms: f64,
    pub positions: usize,
    pub predict_command: Timing,
    /// Independent origin at the duration command's own commit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predict_window: Option<CommandWindow>,
    pub timeline_ms: f64,
}

pub(crate) fn lap(start: &mut Instant) -> f64 {
    let end = Instant::now();
    let ms = end.duration_since(*start).as_secs_f64() * 1000.;
    *start = end;
    ms
}
