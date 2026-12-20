//! Metal resources are private to this module. Commands complete synchronously
//! before a session can read, reset or release its shared storage.
use super::*;
use crate::bluemagpie_v2::acoustic::flow::{FlowOptions, FlowOutputTile};
use anyhow::{Context, anyhow, ensure};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{collections::HashMap, ptr::NonNull, time::Instant};

#[path = "counters.rs"]
mod counters;
#[cfg(test)]
#[path = "decode_probe.rs"]
pub(crate) mod decode_probe;
#[cfg(any(test, feature = "blackbear-validation"))]
#[path = "half_attention.rs"]
mod half_attention;
#[cfg(any(test, feature = "blackbear-validation"))]
#[path = "half_head.rs"]
mod half_head;
#[cfg(test)]
pub(crate) use half_head::{HeadProbe, ProbeMode};
#[path = "mlp_int8.rs"]
mod mlp_int8;
#[cfg(test)]
#[path = "selection.rs"]
pub(crate) mod selection;

type Handle<T> = Retained<ProtocolObject<T>>;

enum Prefetch {
    Off,
    SingleRow,
    #[cfg(any(test, feature = "blackbear-validation"))]
    Int8Token,
}

pub(crate) struct Metal {
    pub(crate) split_k: bool,
    prefetch_kv: Prefetch,
    int8: std::cell::OnceCell<mlp_int8::Packed>,
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub(crate) fuse_int8_mlp: bool,
    #[cfg(any(test, feature = "blackbear-validation"))]
    half_head: std::cell::OnceCell<half_head::HalfHead>,
    #[cfg(any(test, feature = "blackbear-validation"))]
    half_attention: std::cell::OnceCell<half_attention::Packed>,
    #[cfg(test)]
    pub(crate) head_probe: Option<std::rc::Rc<HeadProbe>>,
    packed: Option<Buffer>,
    flow_output_tile: FlowOutputTile,
    small_dit: bool,
    device: Handle<dyn MTLDevice>,
    queue: Handle<dyn MTLCommandQueue>,
    pipelines: HashMap<&'static str, Handle<dyn MTLComputePipelineState>>,
}

pub(crate) struct Buffer(Handle<dyn MTLBuffer>);
pub(crate) struct Commands<'a> {
    backend: &'a Metal,
    batch: Handle<dyn MTLCommandBuffer>,
    encoding: Encoding,
    start: Instant,
    tensor_dispatches: std::cell::Cell<usize>,
    flow_small_dispatches: std::cell::Cell<usize>,
    flow_fused_dispatches: std::cell::Cell<usize>,
    flow_output_dispatches: std::cell::Cell<usize>,
    split_attention_calls: std::cell::Cell<usize>,
    prefetch_calls: std::cell::Cell<usize>,
    int8_token: std::cell::Cell<bool>,
    int8_mlp_calls: std::cell::Cell<usize>,
    #[cfg(any(test, feature = "blackbear-validation"))]
    fused_mlp_calls: std::cell::Cell<usize>,
    #[cfg(test)]
    int8_token_dispatches: std::cell::Cell<usize>,
    #[cfg(any(test, feature = "blackbear-validation"))]
    half_head_calls: std::cell::Cell<usize>,
    #[cfg(any(test, feature = "blackbear-validation"))]
    half_attention_calls: std::cell::Cell<usize>,
}

enum Encoding {
    Normal(Handle<dyn MTLComputeCommandEncoder>),
    Sampled(counters::Counters),
}

enum Program {
    #[cfg(test)]
    BlackBearSelection,
    BlackBearPrefetch,
    BlackBearInt8,
    MixedText,
    Voice,
    V1 {
        small_dit: bool,
    },
    V2(FlowOptions, FlowOutputTile),
}
impl Metal {
    pub(crate) fn voice() -> Result<Self> {
        Self::compile(false, false, false, Some(Program::Voice))
    }
    pub(crate) fn speech(
        tensor_ops: bool,
        flow: FlowOptions,
        output: FlowOutputTile,
    ) -> Result<Self> {
        output.validate(flow, tensor_ops)?;
        Self::compile(tensor_ops, false, false, Some(Program::V2(flow, output)))
    }
    pub(crate) fn mixed_text(tensor_ops: bool) -> Result<Self> {
        Self::compile(tensor_ops, false, false, Some(Program::MixedText))
    }
    pub(crate) fn new(tensor_ops: bool) -> Result<Self> {
        Self::compile(tensor_ops, false, false, None)
    }
    pub(crate) fn blackbear_prefetch(tensor_ops: bool) -> Result<Self> {
        Self::compile(tensor_ops, false, false, Some(Program::BlackBearPrefetch))
    }
    pub(crate) fn blackbear_int8(tensor_ops: bool) -> Result<Self> {
        Self::compile(tensor_ops, false, false, Some(Program::BlackBearInt8))
    }
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub(crate) fn blackbear_int8_prefetch() -> Result<Self> {
        let mut engine = Self::blackbear_int8(true)?;
        engine.prefetch_kv = Prefetch::Int8Token;
        Ok(engine)
    }
    pub(crate) fn flash(tensor_ops: bool) -> Result<Self> {
        Self::compile(tensor_ops, true, false, None)
    }
    #[cfg(feature = "ocr")]
    pub(crate) fn vision(tensor_ops: bool) -> Result<Self> {
        Self::compile(tensor_ops, false, true, None)
    }
    pub(crate) fn magpie(tensor_ops: bool, small_dit: bool) -> Result<Self> {
        ensure!(
            !small_dit || tensor_ops,
            "small DiT tiles require TensorOps"
        );
        Self::compile(tensor_ops, false, false, Some(Program::V1 { small_dit }))
    }
    fn compile(
        tensor_ops: bool,
        flash: bool,
        vision: bool,
        program: Option<Program>,
    ) -> Result<Self> {
        ensure!(
            objc2::available!(macos = 15.0),
            "Metal backend requires macOS 15+"
        );
        let device = MTLCreateSystemDefaultDevice().context("Metal device unavailable")?;
        ensure!(
            device.hasUnifiedMemory() && device.supportsFamily(MTLGPUFamily::Apple7),
            "need Apple7 or newer unified memory GPU"
        );
        let int8 = matches!(program, Some(Program::BlackBearInt8));
        let mut required: usize = if flash { 512 << 20 } else { 4_475_196_384 };
        if int8 {
            required += mlp_int8::EXTRA_BYTES;
        }
        ensure!(
            device.recommendedMaxWorkingSetSize() >= required as u64,
            "insufficient Metal working set"
        );
        let queue = device
            .newCommandQueue()
            .context("Metal command queue creation failed")?;
        let options = MTLCompileOptions::new();
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let mixed = matches!(program, Some(Program::MixedText));
        let mut source = String::from(include_str!("barbet.metal"));
        let mut kernels = vec![
            "embed",
            "gemm",
            "gemv",
            "decode_rows",
            "rms",
            "rotary",
            "attention",
            "attention_parts",
            "attention_merge",
            "conv",
            "scan",
            "swiglu",
            "residual",
            "last_row",
        ];
        let prefetch_kv = matches!(program, Some(Program::BlackBearPrefetch));
        #[cfg(test)]
        if matches!(program, Some(Program::BlackBearSelection)) {
            source.push_str(include_str!("selection.metal"));
            kernels.extend(["bb_scores", "bb_select"]);
        }
        if int8 {
            #[cfg(any(test, feature = "blackbear-validation"))]
            {
                source.push_str(include_str!("half_head.metal"));
                kernels.extend(["pack_half_head", "gemv_half_head"]);
                source.push_str("\n#define VALIDATE_Q8_SWIGLU 1\n");
                kernels.push("swiglu_q8");
            }
            #[cfg(test)]
            {
                source.push_str("\n#define DIAGNOSTIC_Q8 1\n");
                kernels.extend(["verify_q8", "verify_f32"]);
                source.push_str(include_str!("mlp_int4.metal"));
                kernels.extend(["expand_q8", "pack_q4", "expand_q4", "gemv_q4"]);
            }
            source.push_str(include_str!("mlp_int8.metal"));
            kernels.extend(["pack_q8", "gemv_q8"]);
        }
        // D129 compiles the same pipelines for both INT8 controls and candidates.
        if prefetch_kv || (int8 && cfg!(any(test, feature = "blackbear-validation"))) {
            source.push_str(include_str!("kv_prefetch.metal"));
            kernels.push("ahead_8");
        }
        if mixed {
            source.insert_str(0, "#define MIXED_TEXT 1\n");
            source.push_str(include_str!("mixed.metal"));
            kernels.extend(["pack_bf16", "round_bf16"]);
        }
        if flash {
            source.push_str(include_str!("../flash/encoder.metal"));
            kernels = vec![
                "gemm",
                "gemv",
                "residual",
                "flash_append",
                "flash_bias",
                "flash_greedy",
                "flash_norm",
                "flash_condition",
                "flash_modulate",
                "flash_attention",
                "flash_gate",
                "flash_glu",
                "flash_depth",
                "flash_half_add",
            ];
        }
        if vision {
            #[cfg(feature = "ocr")]
            {
                source.push_str(include_str!("../sikadeer/vision.metal"));
                kernels = vec![
                    "gemm",
                    "gemv",
                    "ocr_patch",
                    "ocr_depth",
                    "ocr_norm",
                    "ocr_bias",
                    "ocr_add",
                    "ocr_rotate",
                    "ocr_attention",
                ];
            }
        }
        if let Some(Program::Voice) = program {
            source.push_str(include_str!("../bluemagpie_v2/voice.metal"));
            kernels = vec!["v2_voice_linear", "v2_voice_norm"];
        }
        let mut flow_output_tile = FlowOutputTile::Inherit;
        if let Some(Program::V2(..)) = program {
            source.push_str(include_str!("../bluemagpie_v2/acoustic.metal"));
            kernels = vec![
                "gemm",
                "gemv",
                "v2_norm",
                "v2_timing_attention",
                "v2_conv",
                "v2_bias",
                "v2_inject",
                "v2_skip",
                "v2_pack",
                "v2_merge",
            ];
        }
        let small_dit = matches!(program, Some(Program::V1 { small_dit: true }));
        if let Some(Program::V1 { .. }) = program {
            ensure!(
                device.recommendedMaxWorkingSetSize() >= 8_000_000_000,
                "insufficient working set for BlueMagpie"
            );
            source.push_str(include_str!("../bluemagpie/acoustic.metal"));
            kernels.extend(["magpie_rms", "magpie_rope", "magpie_attention"]);
        }
        if tensor_ops {
            ensure!(
                objc2::available!(macos = 26.0) && device.supportsFamily(MTLGPUFamily::Metal4),
                "--tensor-ops needs Metal 4 and macOS 26"
            );
            options.setLanguageVersion(MTLLanguageVersion::Version4_0);
            source.push_str(include_str!("tensor.metal"));
            kernels.push("tensor_gemm");
            if small_dit {
                source.push_str(include_str!("../bluemagpie_v2/flow.metal"));
                kernels.push("v2_flow_gemm");
            }
            if let Some(Program::V2(flow, output)) = program
                && flow.small_tiles
            {
                flow_output_tile = output;
                if let Some((rows, cols)) = output.dimensions() {
                    source.push_str(&format!(
                        "\n#define V2_FLOW_OUT_ROWS {rows}\n#define V2_FLOW_OUT_COLS {cols}\n"
                    ));
                    kernels.push("v2_flow_out");
                }
                source.push_str(include_str!("../bluemagpie_v2/flow.metal"));
                kernels.push("v2_flow_gemm");
                if flow.fuse_silu {
                    source.push_str(include_str!("../bluemagpie_v2/fusion.metal"));
                    kernels.push("v2_flow_silu");
                }
            }
        }
        let source = NSString::from_str(&source);
        let lib = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| anyhow!("Metal shader compilation failed: {e}"))?;
        let mut pipelines = HashMap::new();
        for name in kernels {
            let f = lib
                .newFunctionWithName(&NSString::from_str(name))
                .with_context(|| format!("missing kernel {name}"))?;
            let state = device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| anyhow!("{name}: {e}"))?;
            ensure!(
                state.threadExecutionWidth() == 32 && state.maxTotalThreadsPerThreadgroup() >= 128,
                "unsupported SIMD width or threadgroup for {name}"
            );
            pipelines.insert(name, state);
        }
        let mut backend = Self {
            device,
            queue,
            pipelines,
            split_k: false,
            prefetch_kv: if prefetch_kv {
                Prefetch::SingleRow
            } else {
                Prefetch::Off
            },
            int8: Default::default(),
            #[cfg(any(test, feature = "blackbear-validation"))]
            fuse_int8_mlp: false,
            #[cfg(any(test, feature = "blackbear-validation"))]
            half_head: Default::default(),
            #[cfg(any(test, feature = "blackbear-validation"))]
            half_attention: Default::default(),
            #[cfg(test)]
            head_probe: None,
            packed: None,
            flow_output_tile,
            small_dit,
        };
        if mixed {
            // One short-lived matrix input at a time. Commands are serial.
            backend.packed = Some(backend.zeros(1024 * 5120 / 2)?);
        }
        Ok(backend)
    }
    pub(crate) fn name(&self) -> String {
        self.device.name().to_string()
    }
}

impl Storage for Buffer {
    fn read(&self, range: Range<usize>) -> Vec<f32> {
        assert!(range.start <= range.end && range.end <= self.0.length() / 4);
        // SAFETY: shared MTLBuffer storage is aligned for float. Reads follow
        // waitUntilCompleted and return a copy, never a view into a pending batch.
        unsafe {
            std::slice::from_raw_parts(
                self.0.contents().cast::<f32>().as_ptr().add(range.start),
                range.len(),
            )
            .to_vec()
        }
    }
    fn write(&mut self, values: &[f32]) {
        assert!(values.len() <= self.0.length() / 4);
        // SAFETY: the buffer is exclusively held and idle. Source is a Rust slice.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                self.0.contents().cast::<f32>().as_ptr(),
                values.len(),
            )
        }
    }
    fn clear(&mut self) {
        // SAFETY: after completion and before encoding, the CPU owns the bytes.
        unsafe {
            std::ptr::write_bytes(self.0.contents().cast::<u8>().as_ptr(), 0, self.0.length())
        }
    }
}
impl Engine for Metal {
    fn dit_tile(&self) -> usize {
        if self.small_dit {
            16
        } else {
            self.prefill_tile()
        }
    }
    fn prefill_tile(&self) -> usize {
        if self.pipelines.contains_key("tensor_gemm") {
            64
        } else {
            16
        }
    }
    type Buffer = Buffer;
    type Commands<'a> = Commands<'a>;
    fn zeros(&self, count: usize) -> Result<Buffer> {
        let len = count.checked_mul(4).context("buffer size overflow")?;
        let buf = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("cannot allocate {len} shared bytes"))?;
        Ok(Buffer(buf))
    }
    fn upload(&self, data: Vec<f32>) -> Result<Buffer> {
        let mut buf = self.zeros(data.len())?;
        buf.write(&data);
        Ok(buf)
    }
    fn upload_matrix(&self, data: Vec<f32>) -> Result<Buffer> {
        if self.packed.is_none() {
            return self.upload(data);
        }
        ensure!(
            data.len().is_multiple_of(2) && data.iter().all(|x| x.to_bits() & 65535 == 0),
            "expected a BF16 text matrix"
        );
        let buf = self.zeros(data.len() / 2)?;
        // SAFETY: this new shared buffer has exactly data.len() u16 elements,
        // is idle and has no other references. Only BF16 kernels read it.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(buf.0.contents().cast::<u16>().as_ptr(), data.len())
        };
        for (v, x) in dst.iter_mut().zip(data) {
            *v = (x.to_bits() >> 16) as u16;
        }
        Ok(buf)
    }
    fn upload_bf16_matrix(&self, bytes: &[u8]) -> Result<Buffer> {
        ensure!(
            self.packed.is_some()
                && cfg!(target_endian = "little")
                && !bytes.is_empty()
                && bytes.len().is_multiple_of(4),
            "expected packed BF16 pairs for Metal text"
        );
        // SAFETY: Metal copies exactly bytes.len() readable bytes during the
        // call. It owns the new shared storage and retains no pointer to the map.
        let buffer = unsafe {
            self.device.newBufferWithBytes_length_options(
                NonNull::from(bytes).cast(),
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .context("cannot allocate packed BF16 text matrix")?;
        Ok(Buffer(buffer))
    }
    fn begin(&self) -> Result<Commands<'_>> {
        self.commands(false)
    }
    fn begin_sampled(&self) -> Result<Commands<'_>> {
        self.commands(true)
    }
}

impl Metal {
    fn commands(&self, sampled: bool) -> Result<Commands<'_>> {
        let start = Instant::now();
        let batch = self
            .queue
            .commandBuffer()
            .context("cannot create command buffer")?;
        let encoding = if sampled {
            Encoding::Sampled(counters::Counters::new(&self.device)?)
        } else {
            Encoding::Normal(
                batch
                    .computeCommandEncoder()
                    .context("cannot create compute encoder")?,
            )
        };
        #[cfg(test)]
        if let Some(probe) = &self.head_probe {
            probe.mark(0, start);
        }
        Ok(Commands {
            backend: self,
            tensor_dispatches: Default::default(),
            flow_small_dispatches: Default::default(),
            flow_fused_dispatches: Default::default(),
            flow_output_dispatches: Default::default(),
            split_attention_calls: Default::default(),
            prefetch_calls: Default::default(),
            int8_token: Default::default(),
            int8_mlp_calls: Default::default(),
            #[cfg(any(test, feature = "blackbear-validation"))]
            fused_mlp_calls: Default::default(),
            #[cfg(test)]
            int8_token_dispatches: Default::default(),
            #[cfg(any(test, feature = "blackbear-validation"))]
            half_head_calls: Default::default(),
            #[cfg(any(test, feature = "blackbear-validation"))]
            half_attention_calls: Default::default(),
            batch,
            encoding,
            start,
        })
    }
}

fn size(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}

impl Encoder<Buffer> for Commands<'_> {
    #[cfg(test)]
    fn start_draft(&self) -> Result<()> {
        ensure!(
            self.backend.int8.get().is_some()
                && self.backend.half_attention.get().is_none()
                && self.backend.half_head.get().is_none()
                && !self.backend.fuse_int8_mlp
                && matches!(self.backend.prefetch_kv, Prefetch::Off)
                && self.backend.head_probe.is_none(),
            "verification only supports the INT8 control"
        );
        self.int8_token.set(true);
        Ok(())
    }
    #[cfg(any(test, feature = "blackbear-validation"))]
    fn try_int8_swiglu(&self, out: &Buffer, input: &Buffer, gate: &Buffer, up: &Buffer) -> bool {
        if !self.backend.fuse_int8_mlp || !self.int8_token.get() {
            return false;
        }
        self.backend
            .int8
            .get()
            .expect("active INT8 graph")
            .swiglu(self, out, input, gate, up);
        // Two logical projections, encoded as a single Metal dispatch.
        self.int8_mlp_calls.set(self.int8_mlp_calls.get() + 2);
        self.fused_mlp_calls.set(self.fused_mlp_calls.get() + 1);
        true
    }
    #[cfg(test)]
    fn layer_boundary(&self, layer: usize) {
        if let Some(probe) = &self.backend.head_probe {
            probe.mark(layer + 1, self.start);
        }
    }
    fn branch(&self, op: Op, b: &[&Buffer], saved: &Buffer, cut: usize) -> Result<()> {
        // The persistent state advances only over prompt/audio. The existing
        // buffers receive a copy at the fork for suffix and generated tokens.
        let (name, mut p, threads, offset, count) = match op {
            Op::Conv {
                rows,
                width,
                channel,
            } => (
                "conv",
                [rows, width, channel, 0],
                width,
                channel * 4,
                width * 4,
            ),
            Op::Scan { rows } => ("scan", [rows, 0, 0, 0], 3072 * 32, 0, 3072 * 64),
            _ => anyhow::bail!("expected a recurrent operation"),
        };
        ensure!(
            self.backend.packed.is_none() && cut > 0 && cut < p[0],
            "invalid caption split"
        );
        let mut prefix = [b[0]; 9];
        prefix[..b.len()].copy_from_slice(b);
        prefix[1] = saved;
        let end = p[0];
        p[0] = cut;
        self.dispatch(name, p, threads, &prefix[..b.len()]);
        self.op(
            Op::CopyRange {
                src: offset,
                dst: offset,
                count,
            },
            &[b[1], saved],
        );
        p[0] = end;
        p[3] = cut;
        self.dispatch(name, p, threads, b);
        Ok(())
    }

    fn op(&self, op: Op, b: &[&Buffer]) {
        // All non-matrix grids are exact multiples of 128 threads except for
        // small norms and paired Q/K, for which one SIMD group is sufficient.
        let (name, params, threads) = match op {
            Op::Flash(op) => op.dispatch(),
            Op::Magpie(op) => op.dispatch(),
            Op::Speech(op) => op.dispatch(),
            #[cfg(feature = "ocr")]
            Op::Vision(op) => op.dispatch(),
            Op::Embed { rows } => {
                // BlackBear prefills supply embeddings directly. An ID is the
                // only valid entry to the quantized one-token path.
                self.int8_token
                    .set(rows == 1 && self.backend.int8.get().is_some());
                ("embed", [0; 4], rows * 1536)
            }
            #[cfg(test)]
            Op::Linear {
                rows,
                inner,
                cols,
                offset,
            } if self.int8_token.get() && (2..=8).contains(&rows) => {
                let shape = [rows, inner, cols, offset];
                if matches!((inner, cols), (1536, 5120) | (5120, 1536)) {
                    self.backend.int8.get().unwrap().verify_rows(self, shape, b);
                    self.int8_mlp_calls.set(self.int8_mlp_calls.get() + 1);
                    return;
                }
                ("verify_f32", shape, cols * 32)
            }
            Op::Linear {
                rows: 1,
                inner,
                cols,
                offset,
            } if self.int8_token.get() && matches!((inner, cols), (1536, 5120) | (5120, 1536)) => {
                self.backend
                    .int8
                    .get()
                    .expect("active INT8 graph")
                    .dispatch(self, inner, cols, offset, b);
                self.int8_mlp_calls.set(self.int8_mlp_calls.get() + 1);
                return;
            }
            #[cfg(any(test, feature = "blackbear-validation"))]
            Op::Linear {
                rows: 1,
                inner: crate::HIDDEN,
                cols: crate::VOCAB,
                offset: 0,
            } if self.int8_token.get()
                && let Some(head) = self.backend.active_half_head() =>
            {
                assert_eq!(self.int8_mlp_calls.get(), 87);
                assert_eq!(self.half_head_calls.get(), 0);
                head.dispatch(self, b);
                self.half_head_calls.set(self.half_head_calls.get() + 1);
                return;
            }
            #[cfg(any(test, feature = "blackbear-validation"))]
            Op::Linear {
                rows: 1,
                inner,
                cols,
                offset,
            } if self.int8_token.get()
                && let Some(attention) = self.backend.active_half_attention()
                && matches!((inner, cols), (1536, 2048 | 256) | (2048, 1536)) =>
            {
                attention.dispatch(self, inner, cols, offset, b);
                return;
            }
            Op::DecodeLinear { rows, inner, cols } => {
                assert!((2..=4).contains(&rows) && inner.is_multiple_of(4));
                ("decode_rows", [rows, inner, cols, 0], cols * 32)
            }
            Op::CopyRange { src, dst, count } => ("last_row", [src, dst, 0, 0], count),
            // Only the V1 DiT pads to 32 on this engine. The shared kernel
            // has no output offset. In particular it cannot append KV rows.
            Op::Linear {
                rows: 32,
                inner,
                cols,
                offset: 0,
            } if self.backend.small_dit && cols.is_multiple_of(32) => {
                ("v2_flow_gemm", [32, inner, cols, 0], 0)
            }
            Op::Linear {
                rows,
                inner,
                cols,
                offset,
            } if rows % 64 == 0
                && cols % 64 == 0
                && self.backend.pipelines.contains_key("tensor_gemm") =>
            {
                ("tensor_gemm", [rows, inner, cols, offset], 0)
            }
            Op::Linear {
                rows,
                inner,
                cols,
                offset,
            } if rows % 16 == 0 && cols % 32 == 0 => ("gemm", [rows, inner, cols, offset], 0),
            Op::Linear {
                rows,
                inner,
                cols,
                offset,
            } => ("gemv", [rows, inner, cols, offset], rows * cols * 32),
            Op::Norm {
                rows,
                groups,
                offset,
            } => ("rms", [rows, groups, offset, 0], rows * groups * 32),
            Op::Rotary {
                rows,
                heads,
                offset,
            } => ("rotary", [rows, heads, offset, 0], rows * heads * 32),
            Op::Attention { rows, past } => ("attention", [rows, past, 0, 0], rows * 16 * 32),
            Op::Conv {
                rows,
                width,
                channel,
            } => ("conv", [rows, width, channel, 0], width),
            Op::Scan { rows } => ("scan", [rows, 0, 0, 0], 3072 * 32),
            Op::Swiglu { count } => ("swiglu", [0; 4], count),
            Op::Add { count } => ("residual", [0; 4], count),
            Op::Copy { offset, count } => ("last_row", [offset, 0, 0, 0], count),
        };
        if let (
            Some(packed),
            Op::Linear {
                rows,
                inner,
                cols,
                offset,
            },
        ) = (&self.backend.packed, op)
        {
            assert!(
                rows <= 1024 && inner <= 5120 && offset == 0 && (rows * cols).is_multiple_of(32)
            );
            assert_eq!(b[2].0.length(), 2 * inner * cols);
            self.dispatch("pack_bf16", params, rows * inner / 4, &[packed, b[1]]);
            self.dispatch(name, params, threads, &[b[0], packed, b[2]]);
            self.dispatch("round_bf16", params, rows * cols, &[b[0], packed, b[2]]);
        } else if let Op::Attention { rows: 1, past } = op
            && past >= 64
            && self.backend.split_k
            && b.len() == 5
        {
            self.split_attention_calls
                .set(self.split_attention_calls.get() + 1);
            let blocks = (past + 1).div_ceil(32);
            let dims = [1, past, blocks, 0];
            self.dispatch(
                "attention_parts",
                dims,
                16 * blocks * 32,
                &[b[4], b[1], b[2], b[3]],
            );
            self.dispatch("attention_merge", dims, 16 * 32, &[b[0], b[4]]);
        } else if let Op::Attention { rows: 1, past } = op
            && self.prefetch_kv()
        {
            self.prefetch_calls.set(self.prefetch_calls.get() + 1);
            self.dispatch("ahead_8", [1, past, 0, 0], 16 * 32, &b[..4]);
        } else {
            self.dispatch(name, params, threads, b);
        }
    }
    fn finish(self) -> Result<Timing> {
        #[cfg(test)]
        if let Some(probe) = &self.backend.head_probe {
            return probe.finish(self);
        }
        Ok(self.complete(false, None)?.command)
    }
    fn finish_with_window(self, sink: WindowSink<'_>) -> Result<Timing> {
        Ok(self.complete(false, sink)?.command)
    }
    fn finish_measured(self) -> Result<CommandProfile> {
        self.complete(true, None)
    }
}

// GPUStartTime/GPUEndTime use Mach absolute time in seconds. Unlike
// Instant, CLOCK_UPTIME_RAW has the same documented epoch and sleep policy.
pub(crate) fn uptime() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is writable and clock_gettime does not retain its address.
    if unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut ts) } != 0 {
        // Defer reporting the error until the command has completed.
        return f64::NAN;
    }
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

fn command_window(
    start: f64,
    submitted: f64,
    gpu_start: f64,
    gpu_end: f64,
    returned: f64,
    kernel: (f64, f64),
) -> Result<CommandWindow> {
    ensure!(
        start > 0.
            && start <= submitted
            && submitted <= returned
            && returned.is_finite()
            && start <= gpu_start
            && gpu_start < gpu_end
            && gpu_end <= returned,
        "invalid Metal command timestamps"
    );
    let (first, last) = kernel;
    // Driver scheduling is optional evidence. Keep the host and GPU times
    // even when the driver reports no scheduling timestamps for this buffer.
    let scheduling = if first == 0. || last == 0. {
        Scheduling::Unavailable
    } else if start <= first && first <= last && last <= returned {
        Scheduling::Measured {
            start_ms: (first - start) * 1000.,
            end_ms: (last - start) * 1000.,
        }
    } else {
        Scheduling::Invalid
    };
    Ok(CommandWindow {
        #[cfg(test)]
        commit_uptime_s: start,
        #[cfg(test)]
        read_ms: 0.,
        scheduling,
        submit_end_ms: (submitted - start) * 1000.,
        gpu_start_ms: (gpu_start - start) * 1000.,
        gpu_end_ms: (gpu_end - start) * 1000.,
        returned_ms: (returned - start) * 1000.,
    })
}

impl Commands<'_> {
    fn prefetch_kv(&self) -> bool {
        // D132 switches only single-token commands on one resident INT8 graph.
        #[cfg(test)]
        if let Some(probe) = &self.backend.head_probe {
            return self.int8_token.get() && probe.use_prefetch.get();
        }
        match self.backend.prefetch_kv {
            Prefetch::Off => false,
            Prefetch::SingleRow => true,
            #[cfg(any(test, feature = "blackbear-validation"))]
            Prefetch::Int8Token => self.int8_token.get(),
        }
    }

    fn dispatch(&self, name: &'static str, params: [usize; 4], threads: usize, b: &[&Buffer]) {
        #[cfg(test)]
        if self.int8_token.get() {
            self.int8_token_dispatches
                .set(self.int8_token_dispatches.get() + 1);
        }
        // The long output override reuses v2_flow_gemm. It needs no
        // extra pipeline. Count only the calls that switched from 64x64.
        let (name, flow_rows, flow_cols) = if let ("v2_flow_gemm", [rows, 4096, 1024, _]) =
            (name, params)
            && let Some((height, width)) = self.backend.flow_output_tile.for_rows(rows)
        {
            self.flow_output_dispatches
                .set(self.flow_output_dispatches.get() + 1);
            ("v2_flow_out", height, width)
        } else if name == "v2_flow_gemm" && params[0] > 512 {
            debug_assert_eq!(self.backend.flow_output_tile, FlowOutputTile::Long16x32);
            debug_assert_eq!((params[1], params[2]), (4096, 1024));
            self.flow_output_dispatches
                .set(self.flow_output_dispatches.get() + 1);
            (name, 16, 32)
        } else {
            (name, 16, 32)
        };
        let (grid, group) = if name == "tensor_gemm" {
            self.tensor_dispatches.set(self.tensor_dispatches.get() + 1);
            (size(params[2] / 64, params[0] / 64), size(128, 1))
        } else if matches!(name, "v2_flow_gemm" | "v2_flow_silu" | "v2_flow_out") {
            if name == "v2_flow_silu" {
                self.flow_fused_dispatches
                    .set(self.flow_fused_dispatches.get() + 1);
            }
            self.flow_small_dispatches
                .set(self.flow_small_dispatches.get() + 1);
            self.tensor_dispatches.set(self.tensor_dispatches.get() + 1);
            (
                size(params[2] / flow_cols, params[0].div_ceil(flow_rows)),
                size(32, 1),
            )
        } else if name == "gemm" {
            (size(params[2] / 32, params[0] / 16), size(32, 1))
        } else if name == "last_row" && threads == 24 {
            // Mamba dt has exactly 24 elements per lane. Copying a full SIMD
            // group would overrun the final row. This kernel has no reductions.
            (size(1, 1), size(24, 1))
        } else {
            let width = if threads.is_multiple_of(128) { 128 } else { 32 };
            assert!(threads.is_multiple_of(width));
            (size(threads / width, 1), size(width, 1))
        };
        let params = params.map(|v| u32::try_from(v).unwrap());
        let run = |encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>| {
            encoder.setComputePipelineState(&self.backend.pipelines[name]);
            // SAFETY: fixed graph bindings 0..=8 have the layout in barbet.metal.
            // Slot 9 is an inline uint4 copied by Metal. The command buffer retains
            // every MTLBuffer until completion. All offsets above count float elements.
            unsafe {
                for (i, buf) in b.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(&buf.0), 0, i);
                }
                encoder.setBytes_length_atIndex(NonNull::from(&params).cast(), 16, 9);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, group);
        };
        match &self.encoding {
            Encoding::Normal(encoder) => run(encoder),
            Encoding::Sampled(trace) => trace.record(&self.batch, name, params, run),
        }
    }
    fn complete(self, measured: bool, window: WindowSink<'_>) -> Result<CommandProfile> {
        let counters = match self.encoding {
            Encoding::Normal(encoder) => {
                encoder.endEncoding();
                None
            }
            Encoding::Sampled(c) => {
                c.check()?;
                Some((c, counters::clock(&self.backend.device)))
            }
        };
        let encode_ms = self.start.elapsed().as_secs_f64() * 1000.;
        let submit = Instant::now();
        let stamp = || if window.is_some() { uptime() } else { 0. };
        let capture = interval::active();
        let start = if capture { uptime() } else { stamp() };
        self.batch.commit();
        let submitted = stamp();
        let submit_ms = if measured {
            submit.elapsed().as_secs_f64() * 1000.
        } else {
            0.
        };
        self.batch.waitUntilCompleted();
        let returned = stamp();
        let wait_ms = submit.elapsed().as_secs_f64() * 1000.;
        ensure!(
            self.batch.status() == MTLCommandBufferStatus::Completed,
            "Metal command failed: {:?}",
            self.batch.error()
        );
        let gpu_start = self.batch.GPUStartTime();
        let gpu_end = self.batch.GPUEndTime();
        let gpu_ms = (gpu_end - gpu_start) * 1000.;
        if capture {
            interval::record(start, gpu_start, gpu_end)?;
        }
        if let Some(out) = window {
            *out = Some(command_window(
                start,
                submitted,
                gpu_start,
                gpu_end,
                returned,
                (self.batch.kernelStartTime(), self.batch.kernelEndTime()),
            )?);
        }
        let stages = if let Some((c, start)) = counters {
            c.resolve(start, counters::clock(&self.backend.device))?
        } else {
            Default::default()
        };
        Ok(CommandProfile {
            submit_ms,
            stages,
            command: Timing {
                encode_ms,
                wait_ms,
                gpu_ms,
                tensor_dispatches: self.tensor_dispatches.get(),
                flow_small_dispatches: self.flow_small_dispatches.get(),
                flow_fused_dispatches: self.flow_fused_dispatches.get(),
                flow_output_dispatches: self.flow_output_dispatches.get(),
                split_attention_calls: self.split_attention_calls.get(),
                prefetch_calls: self.prefetch_calls.get(),
                int8_mlp_calls: self.int8_mlp_calls.get(),
                #[cfg(any(test, feature = "blackbear-validation"))]
                fused_mlp_calls: self.fused_mlp_calls.get(),
                #[cfg(test)]
                int8_token_dispatches: self.int8_token_dispatches.get(),
                #[cfg(any(test, feature = "blackbear-validation"))]
                half_head_calls: self.half_head_calls.get(),
                #[cfg(any(test, feature = "blackbear-validation"))]
                half_attention_calls: self.half_attention_calls.get(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cpu::Cpu;

    #[test]
    fn command_window_uses_one_epoch_and_allows_overlap() -> Result<()> {
        let w = command_window(30., 30.002, 30.001, 30.008, 30.012, (30.0005, 30.0015))?;
        assert_eq!(w.commit_uptime_s, 30.);
        assert!(serde_json::to_value(w)?.get("commit_uptime_s").is_none());
        assert!((w.submit_end_ms - 2.).abs() < 1e-8);
        assert!((w.gpu_start_ms - 1.).abs() < 1e-8);
        assert!((w.gpu_end_ms - 8.).abs() < 1e-8);
        assert!((w.returned_ms - 12.).abs() < 1e-8);
        let Scheduling::Measured { start_ms, end_ms } = w.scheduling else {
            anyhow::bail!("lost overlapping CPU schedule")
        };
        assert!((start_ms - 0.5).abs() < 1e-8);
        assert!((end_ms - 1.5).abs() < 1e-8);
        for (submit, start, end, returned) in [
            (1., 0., 0., 3.),
            (4., 1., 2., 3.),
            (1., 2., 1., 3.),
            (1., 2., 4., 3.),
            (1., 2., 3., f64::NAN),
        ] {
            assert!(command_window(1., submit, start, end, returned, (0., 0.)).is_err());
        }
        Ok(())
    }

    #[test]
    fn scheduling_does_not_replace_missing_times_with_zero() -> Result<()> {
        for kernel in [
            (0., 0.),
            (0., 2.),
            (1., 0.),
            (0.5, 2.),
            (3., 2.),
            (2., 5.),
            (f64::NAN, 2.),
            (2., f64::INFINITY),
        ] {
            let w = command_window(1., 1.1, 2., 3., 4., kernel)?;
            assert_eq!(w.gpu_start_ms, 1000.);
            let value = serde_json::to_value(w)?;
            let status = if kernel.0 == 0. || kernel.1 == 0. {
                "unavailable"
            } else {
                "invalid"
            };
            assert_eq!(value["scheduling"], serde_json::json!({"status":status}));
        }
        let w = command_window(1., 1.1, 2., 3., 4., (1., 1.))?;
        assert!(matches!(
            w.scheduling,
            Scheduling::Measured {
                start_ms: 0.,
                end_ms: 0.
            }
        ));
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned V2 encoder and Metal 4"]
    fn direct_matrices() -> Result<()> {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../.local/barbet-sft-25f6d3f");
        let artifact = crate::Artifact::v2_encoder(&folder)?;
        assert!(Metal::new(false)?.upload_bf16_matrix(&[0; 4]).is_err());
        for tensor_ops in [false, true] {
            let engine = Metal::mixed_text(tensor_ops)?;
            for n in [0, 1, 2, 3, 6] {
                assert!(engine.upload_bf16_matrix(&[0; 8][..n]).is_err());
            }
            let mut count = 0;
            let mut bytes = 0;
            for (name, view) in artifact.tensor_views() {
                if !crate::graph::is_text_matrix(name) {
                    continue;
                }
                let src = view.bf16_matrix()?;
                let direct = engine.upload_bf16_matrix(src)?;
                let packed = engine.upload_matrix(view.expand())?;
                for buffer in [direct, packed] {
                    assert_eq!(buffer.0.length(), src.len());
                    // SAFETY: the owned shared buffer has no pending commands
                    // and is kept alive for the entire byte comparison.
                    let dst = unsafe {
                        std::slice::from_raw_parts(
                            buffer.0.contents().cast::<u8>().as_ptr(),
                            src.len(),
                        )
                    };
                    assert!(dst == src, "matrix mismatch: {name}");
                }
                bytes += src.len();
                count += 1;
            }
            assert_eq!((count, bytes), (218, 2_237_128_704));
            eprintln!(
                "tensor_ops={tensor_ops} {count} matrices {bytes} bytes, source and both uploads match"
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires Metal and unified memory"]
    fn operator_parity() -> Result<()> {
        parity(false)
    }
    #[test]
    #[ignore = "requires Metal 4 and unified memory"]
    fn tensor_parity() -> Result<()> {
        parity(true)
    }

    fn parity(tensor_ops: bool) -> Result<()> {
        let mut metal = Metal::new(tensor_ops)?;
        metal.split_k = true;
        for (op, sizes, output) in [
            (
                Op::Linear {
                    rows: 1,
                    inner: 1536,
                    cols: 5120,
                    offset: 0,
                },
                vec![5120, 1536, 5120 * 1536],
                5120,
            ),
            (
                Op::Linear {
                    rows: 256,
                    inner: 1536,
                    cols: 5120,
                    offset: 0,
                },
                vec![5120 * 256, 1536 * 256, 5120 * 1536],
                5120 * 256,
            ),
            (
                Op::Attention {
                    rows: 1,
                    past: 1023,
                },
                vec![2048, 2048, 256 * 1024, 256 * 1024],
                2048,
            ),
            (
                Op::Attention {
                    rows: 1,
                    past: 1023,
                },
                vec![
                    2048,
                    2048,
                    256 * 1024,
                    256 * 1024,
                    crate::graph::attention_scratch(1024),
                ],
                2048,
            ),
            (
                Op::Attention {
                    rows: 1,
                    past: 1054,
                },
                vec![
                    2048,
                    2048,
                    256 * 1055,
                    256 * 1055,
                    crate::graph::attention_scratch(1055),
                ],
                2048,
            ),
            (
                Op::Attention {
                    rows: 256,
                    past: 768,
                },
                vec![2048 * 256, 2048 * 256, 256 * 1024, 256 * 1024],
                2048 * 256,
            ),
            (
                Op::Conv {
                    rows: 256,
                    width: 3072,
                    channel: 0,
                },
                vec![3072 * 256, 3328 * 4, 3072 * 4, 3072],
                3072 * 256,
            ),
            (
                Op::Scan { rows: 256 },
                vec![
                    3072 * 256,
                    3072 * 64,
                    128 * 256,
                    128 * 256,
                    24 * 256,
                    3072 * 256,
                    24,
                    24,
                    24,
                ],
                3072 * 256,
            ),
            (
                Op::Rotary {
                    rows: 1,
                    heads: 2,
                    offset: 256,
                },
                vec![512, 128, 128],
                512,
            ),
            (
                Op::Norm {
                    rows: 2,
                    groups: 2,
                    offset: 0,
                },
                vec![6144, 6144, 3072],
                6144,
            ),
            (Op::Swiglu { count: 5120 }, vec![5120, 5120], 5120),
        ] {
            let mut host = Vec::new();
            let mut gpu = Vec::new();
            let mut seed = 9u32;
            for n in sizes {
                let data: Vec<f32> = (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((seed >> 8) as f32 / 16777216. - 0.5) * 0.2
                    })
                    .collect();
                host.push(Cpu.upload(data.clone())?);
                gpu.push(metal.upload(data)?);
            }
            Cpu.op(op, &host.iter().collect::<Vec<_>>());
            let bindings = gpu.iter().collect::<Vec<_>>();
            let cmd = metal.begin()?;
            cmd.op(op, &bindings);
            cmd.finish()?;
            for i in 0..=usize::from(matches!(op, Op::Conv { .. } | Op::Scan { .. })) {
                let n = if i == 0 {
                    output
                } else {
                    host[i].borrow().len()
                };
                let cpu = host[i].read(0..n);
                let actual = gpu[i].read(0..n);
                for (j, (&x, &y)) in cpu.iter().zip(&actual).enumerate() {
                    assert!(
                        (x - y).abs() <= 1e-5 + 1e-4 * x.abs(),
                        "{op:?} binding {i} index {j}: {x} vs {y}"
                    );
                }
            }
            let cmd = metal.begin()?;
            for _ in 0..10 {
                cmd.op(op, &bindings);
            }
            println!("{op:?}: {:.3} us/op", cmd.finish()?.gpu_ms * 100.);
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires Metal 4 TensorOps"]
fn v2_flow_tile_parity() -> Result<()> {
    for tile in [
        FlowOutputTile::Inherit,
        FlowOutputTile::Tile16x16,
        FlowOutputTile::Tile16x64,
        FlowOutputTile::Tile32x32,
        FlowOutputTile::Long16x32,
    ] {
        check_flow_tile(tile)?;
    }
    Ok(())
}

#[cfg(test)]
fn check_flow_tile(tile: FlowOutputTile) -> Result<()> {
    use crate::bluemagpie_v2::ops::SpeechOp;
    let m = Metal::speech(
        true,
        FlowOptions {
            small_tiles: true,
            ..Default::default()
        },
        tile,
    )?;
    let mut seed = 17_u32;
    let mut generate = |len| {
        m.upload(
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32) as f32 / 2147483648.
                })
                .collect(),
        )
    };
    let long = tile == FlowOutputTile::Long16x32;
    let x = generate(if long { 2048 * 4096 } else { 512 * 4096 })?;
    let w = generate(1024 * 4096)?;
    for (inner, cols) in [(1024, 4096), (4096, 1024)] {
        let limit = if long && inner == 4096 { 2048 } else { 512 };
        let baseline = m.zeros(limit * cols)?;
        let cmd = m.begin()?;
        cmd.op(
            Op::Linear {
                rows: limit,
                inner,
                cols,
                offset: 0,
            },
            &[&baseline, &x, &w],
        );
        let t = cmd.finish()?;
        ensure!(
            t.tensor_dispatches == 1
                && t.flow_small_dispatches == 0
                && t.flow_output_dispatches == 0,
            "expected baseline"
        );
        let expected = baseline.read(0..limit * cols);
        let aligned = (16..=limit).step_by(16);
        // Include batches that would appear 32-aligned after 16-row padding.
        let partial = (14..=510)
            .step_by(16)
            .filter(|_| tile == FlowOutputTile::Tile32x32);
        let tails = (514..limit).step_by(16);
        for rows in aligned.chain(partial).chain(tails) {
            let padded = usize::next_multiple_of(rows, 16);
            let candidate = m.upload(vec![f32::NAN; (padded + 16) * cols])?;
            let cmd = m.begin()?;
            cmd.op(
                Op::Speech(SpeechOp::FlowGemm { rows, inner, cols }),
                &[&candidate, &x, &w],
            );
            let s = cmd.finish()?;
            let overridden = inner == 4096
                && match tile {
                    FlowOutputTile::Inherit => false,
                    FlowOutputTile::Tile32x32 => rows % 32 == 0,
                    FlowOutputTile::Long16x32 => rows > 512,
                    _ => true,
                };
            ensure!(
                s.tensor_dispatches == 1
                    && s.flow_small_dispatches == 1
                    && s.flow_output_dispatches == usize::from(overridden),
                "wrong compact dispatch {tile:?} M={rows} N={cols} K={inner}"
            );
            ensure!(
                candidate
                    .read(padded * cols..(padded + 16) * cols)
                    .iter()
                    .all(|v| v.is_nan()),
                "wrote beyond 16-row padding {tile:?} M={rows} N={cols} K={inner}"
            );
            let actual = candidate.read(0..padded * cols);
            ensure!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits() && a.is_finite()),
                "FP32 mismatch M={rows} N={cols} K={inner}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires Metal 4 TensorOps"]
fn v2_flow_fusion_parity() -> Result<()> {
    use crate::bluemagpie_v2::ops::{Activation, SpeechOp};
    const D: usize = 1024;
    const WIDTH: usize = 4 * D;
    let m = Metal::speech(
        true,
        FlowOptions {
            small_tiles: true,
            fuse_silu: true,
            ..Default::default()
        },
        FlowOutputTile::Inherit,
    )?;
    let mut seed = 17_u32;
    let mut generate = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / 2147483648.
            })
            .collect::<Vec<_>>()
    };
    let x = m.upload(generate(512 * D))?;
    let w = m.upload(generate(D * WIDTH))?;
    let mut biases = generate(WIDTH);
    biases[..4].copy_from_slice(&[-100., 100., 0., -0.]);
    let bias = m.upload(biases)?;
    let reference = m.zeros(512 * WIDTH)?;
    let cmd = m.begin()?;
    cmd.op(
        Op::Speech(SpeechOp::FlowGemm {
            rows: 512,
            inner: D,
            cols: WIDTH,
        }),
        &[&reference, &x, &w],
    );
    cmd.op(
        Op::Speech(SpeechOp::Bias {
            rows: 512,
            width: WIDTH,
            act: Activation::Silu,
        }),
        &[&reference, &bias],
    );
    let t = cmd.finish()?;
    assert_eq!(
        (
            t.tensor_dispatches,
            t.flow_small_dispatches,
            t.flow_fused_dispatches
        ),
        (1, 1, 0)
    );
    let expected = reference.read(0..512 * WIDTH);
    // Each output grid has one guard row. Check all padded elements as
    // well as all possible valid prefixes of the 16-row tile.
    for rows in (16..=512).step_by(16) {
        let len = rows * WIDTH;
        let candidate = m.upload(vec![f32::NAN; len + WIDTH])?;
        let cmd = m.begin()?;
        cmd.op(
            Op::Speech(SpeechOp::FlowSilu { rows }),
            &[&candidate, &x, &w, &bias],
        );
        let t = cmd.finish()?;
        assert_eq!(
            (
                t.tensor_dispatches,
                t.flow_small_dispatches,
                t.flow_fused_dispatches
            ),
            (1, 1, 1)
        );
        let actual = candidate.read(0..len + WIDTH);
        assert!(
            actual[len..].iter().all(|x| x.is_nan()),
            "guard overwritten at M={rows}"
        );
        if let Some(i) = (0..len)
            .find(|&i| !actual[i].is_finite() || actual[i].to_bits() != expected[i].to_bits())
        {
            anyhow::bail!(
                "fused FP32 mismatch M={rows} row={} col={} bits={:08x}/{:08x}",
                i / WIDTH,
                i % WIDTH,
                actual[i].to_bits(),
                expected[i].to_bits()
            );
        }
    }
    Ok(())
}
