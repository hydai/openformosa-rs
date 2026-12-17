//! Operators shared by the CPU reference and the Metal command encoder.
use anyhow::Result;
use std::ops::Range;

pub(crate) mod cpu;

pub(crate) trait Storage: Sized {
    fn read(&self, range: Range<usize>) -> Vec<f32>;
    fn write(&mut self, values: &[f32]);
    fn clear(&mut self);
}

pub(crate) trait Engine {
    type Buffer: Storage;
    type Commands<'a>: Encoder<Self::Buffer>
    where
        Self: 'a;
    fn zeros(&self, count: usize) -> Result<Self::Buffer>;
    fn upload(&self, data: Vec<f32>) -> Result<Self::Buffer>;
    fn begin(&self) -> Result<Self::Commands<'_>>;
}

// Each operation declares its dimensions in elements. Only bindings from the
// validated, fixed-shape graph may be encoded. The first binding is the output.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Op {
    Flash(crate::flash::ops::FlashOp),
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
    Last {
        offset: usize,
    },
}

#[derive(Default, Debug, Clone, Copy, serde::Serialize)]
pub struct Timing {
    pub encode_ms: f64,
    pub wait_ms: f64,
    pub gpu_ms: f64,
    pub tensor_dispatches: usize,
    pub split_attention_calls: usize,
}

pub(crate) trait Encoder<B> {
    fn op(&self, op: Op, buffers: &[&B]);
    fn finish(self) -> Result<Timing>;
}
#[cfg(target_os = "macos")]
pub(crate) mod metal;
