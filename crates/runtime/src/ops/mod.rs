//! Operators shared by the CPU reference and the Metal command encoder.
use anyhow::Result;
use std::ops::Range;

pub(crate) mod cpu;
pub(crate) mod interval;

pub(crate) trait Storage: Sized {
    fn metal_bytes(&self) -> usize {
        0
    }
    fn read(&self, range: Range<usize>) -> Vec<f32>;
    fn write(&mut self, values: &[f32]);
    fn clear(&mut self);
}

pub(crate) trait Engine {
    // Preferred row tile for dense multimodal prefill. Causal state stays unpadded.
    fn prefill_tile(&self) -> usize {
        1
    }
    type Buffer: Storage;
    type Commands<'a>: Encoder<Self::Buffer>
    where
        Self: 'a;
    fn zeros(&self, count: usize) -> Result<Self::Buffer>;
    fn upload(&self, data: Vec<f32>) -> Result<Self::Buffer>;
    /// Matrix bindings can use different storage from arithmetic parameters.
    fn upload_matrix(&self, data: Vec<f32>) -> Result<Self::Buffer> {
        self.upload(data)
    }
    /// Only a backend with packed BF16 text kernels may consume this layout.
    fn upload_bf16_matrix(&self, _bytes: &[u8]) -> Result<Self::Buffer> {
        anyhow::bail!("direct BF16 upload requires mixed Metal text")
    }
    /// Only the acoustic FFN accepts BF16 weights with FP32 activations.
    fn upload_flow_bf16(&self, _values: &[f32]) -> Result<Self::Buffer> {
        anyhow::bail!("BF16 flow requires dedicated Metal pipelines")
    }
    fn begin(&self) -> Result<Self::Commands<'_>>;
    /// Counter attachments change the encoder boundaries. Never turn them on
    /// implicitly or substitute a regular batch when the counters are missing.
    fn begin_sampled(&self) -> Result<Self::Commands<'_>> {
        anyhow::bail!("Metal stage counters unavailable")
    }
}

// Each operation declares its dimensions in elements. Only bindings from the
// validated, fixed-shape graph may be encoded. The first binding is the output.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Op {
    Flash(crate::flash::ops::FlashOp),
    Magpie(crate::bluemagpie::ops::Primitive),
    Speech(crate::bluemagpie_v2::ops::SpeechOp),
    #[cfg(feature = "ocr")]
    Vision(crate::sikadeer::ops::VisionOp),
    Embed {
        rows: usize,
    },
    Linear {
        rows: usize,
        inner: usize,
        cols: usize,
        offset: usize,
    },
    Norm {
        rows: usize,
        groups: usize,
        offset: usize,
    },
    Rotary {
        rows: usize,
        heads: usize,
        offset: usize,
    },
    Attention {
        rows: usize,
        past: usize,
    },
    Conv {
        rows: usize,
        width: usize,
        channel: usize,
    },
    Scan {
        rows: usize,
    },
    Swiglu {
        count: usize,
    },
    Add {
        count: usize,
    },
    Copy {
        offset: usize,
        count: usize,
    },
}

#[derive(Default, Debug, Clone, Copy, serde::Serialize)]
pub struct Timing {
    pub encode_ms: f64,
    pub wait_ms: f64,
    pub gpu_ms: f64,
    pub tensor_dispatches: usize,
    #[serde(skip)]
    pub flow_small_dispatches: usize,
    #[serde(skip)]
    pub flow_fused_dispatches: usize,
    #[serde(skip)]
    pub flow_output_dispatches: usize,
    #[serde(skip)]
    pub flow_bf16_dispatches: [usize; 2],
    pub split_attention_calls: usize,
}

/// Milliseconds from entry to commit(), all on the Mach uptime clock.
/// GPU execution can start before commit() returns.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct CommandWindow {
    pub submit_end_ms: f64,
    pub gpu_start_ms: f64,
    pub gpu_end_ms: f64,
    pub returned_ms: f64,
    pub scheduling: Scheduling,
}

/// CPU scheduling of this command buffer, relative to the same commit as
/// CommandWindow. Its interval may overlap commit or GPU execution.
#[derive(Debug, Clone, Copy, serde::Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Scheduling {
    Measured {
        start_ms: f64,
        end_ms: f64,
    },
    /// At least one Metal timestamp was zero.
    Unavailable,
    /// Non-finite, reversed, or outside the host's observed command window.
    Invalid,
}

/// No sink means profiling is disabled. An empty result means no Metal
/// command ran (CPU, number-head reuse or a cached chunk).
pub(crate) type WindowSink<'a> = Option<&'a mut Option<CommandWindow>>;

#[derive(Default, Debug, serde::Serialize)]
pub struct StageTime {
    pub calls: usize,
    pub gpu_ms: f64,
}

#[derive(Default, Debug, serde::Serialize)]
pub struct CommandProfile {
    pub command: Timing,
    /// commit() only. command.wait_ms includes this interval.
    pub submit_ms: f64,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub stages: std::collections::BTreeMap<&'static str, StageTime>,
}

pub(crate) trait Encoder<B> {
    fn op(&self, op: Op, buffers: &[&B]);
    fn finish(self) -> Result<Timing>;
    fn finish_with_window(self, _sink: WindowSink<'_>) -> Result<Timing>
    where
        Self: Sized,
    {
        self.finish()
    }
    fn finish_measured(self) -> Result<CommandProfile>
    where
        Self: Sized,
    {
        anyhow::bail!("Metal command timings unavailable")
    }
}
#[cfg(target_os = "macos")]
pub(crate) mod metal;
