//! Test-only wrapper around the real FP32 Metal engine. Per-instance selection
//! lets one resident graph run control and sampled passes on the same buffers.
use super::*;
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

pub(crate) fn projection(inner: u32, cols: u32) -> &'static str {
    match (inner, cols) {
        (1536, 5120) => "mlp_gate_up",
        (5120, 1536) => "mlp_down",
        (1536, 2048) => "attn_q",
        (1536, 256) => "attn_kv",
        (2048, 1536) => "attn_out",
        (1536, 3072) => "mamba_xz",
        (1536, 128) => "mamba_bc",
        (1536, 24) => "mamba_dt",
        (3072, 1536) => "mamba_out",
        (1536, n) if n as usize == crate::VOCAB => "lm_head",
        _ => "gemv",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Variant {
    Control,
    Counters,
    One,
    Two,
    Four,
    Ahead4,
    Ahead8,
    Ahead16,
    Int8,
    Int8Counters,
    Int8Mamba,
    Int4,
}

impl Variant {
    pub(crate) fn quantized(self) -> bool {
        matches!(
            self,
            Self::Int8 | Self::Int8Counters | Self::Int8Mamba | Self::Int4
        )
    }

    fn sampled(self) -> bool {
        matches!(self, Self::Counters | Self::Int8Counters)
    }

    fn attention(self) -> Option<&'static str> {
        match self {
            Self::Ahead4 => Some("ahead_4"),
            Self::Ahead8 => Some("ahead_8"),
            Self::Ahead16 => Some("ahead_16"),
            _ => None,
        }
    }
    fn kernel(self) -> Option<(&'static str, usize)> {
        match self {
            Self::One => Some(("single_1", 1)),
            Self::Two => Some(("single_2", 2)),
            Self::Four => Some(("single_4", 4)),
            _ => None,
        }
    }
}

pub(crate) struct Probe {
    metal: Metal,
    variant: Cell<Variant>,
    calls: Cell<usize>,
    samples: RefCell<Vec<CommandProfile>>,
    quantized: std::cell::OnceCell<mlp_int8::Packed>,
    mamba: std::cell::OnceCell<Vec<(NonNull<std::ffi::c_void>, Buffer)>>,
}

impl Probe {
    pub(crate) fn new(experiments: bool) -> Result<Rc<Self>> {
        let mut metal = Metal::new(true)?;
        if experiments {
            let options = MTLCompileOptions::new();
            options.setMathMode(MTLMathMode::Safe);
            options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
            let source = NSString::from_str(concat!(
                "#define PROBE_KV_WIDTHS 1\n",
                include_str!("decode_probe.metal"),
                include_str!("kv_prefetch.metal")
            ));
            let lib = metal
                .device
                .newLibraryWithSource_options_error(&source, Some(&options))
                .map_err(|e| anyhow!("single row Metal: {e}"))?;
            for name in [
                "single_1", "single_2", "single_4", "ahead_4", "ahead_8", "ahead_16",
            ] {
                let fun = lib
                    .newFunctionWithName(&NSString::from_str(name))
                    .context("missing test kernel")?;
                let state = metal
                    .device
                    .newComputePipelineStateWithFunction_error(&fun)
                    .map_err(|e| anyhow!("{name}: {e}"))?;
                ensure!(
                    state.threadExecutionWidth() == 32
                        && state.maxTotalThreadsPerThreadgroup() >= 128,
                    "incompatible single-row pipeline"
                );
                metal.pipelines.insert(name, state);
            }
        }
        Ok(Self::wrap(metal))
    }

    pub(crate) fn quant_probe() -> Result<Rc<Self>> {
        Ok(Self::wrap(Metal::blackbear_int8(true)?))
    }

    pub(crate) fn pack_mamba<'a>(
        &self,
        weights: impl Iterator<Item = &'a Buffer>,
    ) -> Result<usize> {
        let bytes = 21 * 1536 * 3072 * 2;
        ensure!(
            self.quantized.get().is_some()
                && self.metal.device.recommendedMaxWorkingSetSize()
                    >= (4_475_196_384 + mlp_int8::EXTRA_BYTES + bytes) as u64,
            "need INT8 and space for FP16 Mamba"
        );
        let invalid = self.metal.upload(vec![0.])?;
        let cmd = self.metal.begin()?;
        let mut matrices = Vec::new();
        for src in weights {
            let ptr = src.0.contents();
            ensure!(
                matrices.len() < 21 && matrices.iter().all(|(p, _)| *p != ptr),
                "invalid Mamba matrix"
            );
            matrices.push((
                ptr,
                half_head::encode_half(&cmd, src, 1536 * 3072, &invalid)?,
            ));
        }
        cmd.finish()?;
        ensure!(
            invalid.read(0..1)[0].to_bits() == 0
                && matrices.len() == 21
                && matrices.iter().map(|(_, b)| b.0.length()).sum::<usize>() == bytes,
            "invalid FP16 Mamba weights"
        );
        ensure!(self.mamba.set(matrices).is_ok(), "already packed Mamba");
        Ok(bytes)
    }

    pub(crate) fn pack_mlp<'a>(
        &self,
        weights: impl Iterator<Item = &'a Buffer>,
        group: usize,
        variant: Variant,
    ) -> Result<Value> {
        let format = match (variant, group) {
            (Variant::Int8, 32) => mlp_int8::Format::Int8,
            (Variant::Int8, 128) => mlp_int8::Format::WideInt8,
            (Variant::Int4, 32) => mlp_int8::Format::Int4,
            _ => anyhow::bail!("unsupported MLP experiment"),
        };
        let start = Instant::now();
        let (packed, timing) = mlp_int8::Packed::build(&self.metal, weights, format)?;
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        let bytes = packed.bytes();
        ensure!(self.quantized.set(packed).is_ok(), "already compressed");
        Ok(
            json!({"group":group,"variant":variant,"original_mlp_bytes":87_u64*1536*5120*4,
            "extra_bytes":bytes,"host_ms":elapsed,"gpu_ms":timing.gpu_ms}),
        )
    }

    pub(crate) fn expansion_times(&self) -> Result<Vec<f64>> {
        self.quantized
            .get()
            .context("pack before expanding")?
            .expansion_times(&self.metal)
    }

    fn wrap(metal: Metal) -> Rc<Self> {
        Rc::new(Self {
            metal,
            variant: Cell::new(Variant::Control),
            calls: Cell::new(0),
            samples: RefCell::default(),
            quantized: Default::default(),
            mamba: Default::default(),
        })
    }

    pub(crate) fn start(&self, variant: Variant) {
        self.variant.set(variant);
        self.calls.set(0);
        self.samples.borrow_mut().clear();
    }

    pub(crate) fn finish(&self, steps: usize) -> Result<Vec<CommandProfile>> {
        ensure!(
            steps > 0 && self.calls.get() == steps,
            "expected one prefill command and one per next ID"
        );
        let samples = self.samples.take();
        let expected = if self.variant.get().sampled() {
            steps - 1
        } else {
            0
        };
        ensure!(samples.len() == expected, "unexpected counter coverage");
        for sample in &samples {
            // Includes the three checkpoint copies at layers 0, 3 and 28.
            let expected = [
                ("embed", 1),
                ("rms", 66),
                ("rotary", 44),
                ("attention", 22),
                ("attn_q", 22),
                ("attn_kv", 44),
                ("attn_out", 22),
                ("conv", 21),
                ("scan", 7),
                ("mamba_xz", 14),
                ("mamba_bc", 14),
                ("mamba_dt", 7),
                ("mamba_out", 7),
                ("mlp_gate_up", 58),
                ("mlp_down", 29),
                ("residual", 58),
                ("swiglu", 29),
                ("last_row", 3),
                ("lm_head", 1),
            ];
            ensure!(
                sample.stages.len() == expected.len()
                    && expected
                        .iter()
                        .all(
                            |(key, n)| sample.stages.get(key).is_some_and(|t| t.calls == *n
                                && t.gpu_ms.is_finite()
                                && t.gpu_ms > 0.)
                        ),
                "incomplete dispatch attribution: {:?}",
                sample.stages
            );
        }
        Ok(samples)
    }
}

pub(crate) struct Batch<'a> {
    probe: &'a Probe,
    cmd: Commands<'a>,
    variant: Variant,
    switched: Cell<usize>,
    mamba: Cell<usize>,
    token: Cell<bool>,
}

impl Engine for Rc<Probe> {
    type Buffer = Buffer;
    type Commands<'a> = Batch<'a>;
    fn prefill_tile(&self) -> usize {
        self.metal.prefill_tile()
    }
    fn zeros(&self, count: usize) -> Result<Buffer> {
        self.metal.zeros(count)
    }
    fn upload(&self, data: Vec<f32>) -> Result<Buffer> {
        self.metal.upload(data)
    }
    fn begin(&self) -> Result<Batch<'_>> {
        // Diagnostic inputs must fit in one embedding chunk. The caller
        // checks the number of commands and the first row count after replay.
        let i = self.calls.get();
        self.calls.set(i + 1);
        let variant = if i == 0 {
            Variant::Control
        } else {
            self.variant.get()
        };
        let cmd = if variant.sampled() {
            self.metal.begin_sampled()?
        } else {
            self.metal.begin()?
        };
        Ok(Batch {
            probe: self,
            cmd,
            variant,
            switched: Cell::new(0),
            mamba: Cell::new(0),
            token: Cell::new(false),
        })
    }
}

impl Encoder<Buffer> for Batch<'_> {
    fn op(&self, op: Op, b: &[&Buffer]) {
        // Audio prefills enter via Input::Embeddings, even when chunked.
        if let Op::Embed { rows: 1 } = op {
            self.token.set(true);
        }
        if let Op::Linear {
            rows: 1,
            inner,
            cols,
            offset,
        } = op
            && self.variant.quantized()
            && self.token.get()
            && matches!((inner, cols), (1536, 5120) | (5120, 1536))
        {
            self.probe
                .quantized
                .get()
                .expect("quantized matrices")
                .dispatch(&self.cmd, inner, cols, offset, b);
            self.switched.set(self.switched.get() + 1);
        } else if let Op::Linear {
            rows: 1,
            inner,
            cols,
            offset: 0,
        } = op
            && self.variant == Variant::Int8Mamba
            && self.token.get()
            && matches!((inner, cols), (1536, 3072) | (3072, 1536))
        {
            let i = self.mamba.get();
            let (ptr, half) = &self.probe.mamba.get().expect("packed Mamba")[i];
            assert_eq!(b[2].0.contents(), *ptr);
            assert_eq!(inner == 3072, i % 3 == 2);
            self.cmd.dispatch(
                "gemv_half_head",
                [1, inner, cols, 0],
                cols * 32,
                &[b[0], b[1], half],
            );
            self.mamba.set(i + 1);
        } else if let Op::Linear {
            rows: 1,
            inner,
            cols,
            offset,
        } = op
            && let Some((name, n)) = self.variant.kernel()
        {
            assert!(cols.is_multiple_of(n) && inner.is_multiple_of(4));
            self.cmd
                .dispatch(name, [1, inner, cols, offset], cols / n * 32, b);
            self.switched.set(self.switched.get() + 1);
        } else if let Op::Attention { rows: 1, past } = op
            && let Some(name) = self.variant.attention()
        {
            self.cmd.dispatch(name, [1, past, 0, 0], 16 * 32, &b[..4]);
            self.switched.set(self.switched.get() + 1);
        } else {
            self.cmd.op(op, b);
        }
    }
    fn finish(self) -> Result<Timing> {
        ensure!(
            self.mamba.get() == 21 * usize::from(self.variant == Variant::Int8Mamba),
            "wrong FP16 Mamba count"
        );
        // Candidates are dispatched explicitly above. Merely loading their
        // pipelines must never activate the production path in a control.
        ensure!(
            self.cmd.prefetch_calls.get() == 0
                && self.cmd.split_attention_calls.get() == 0
                && self.cmd.int8_mlp_calls.get() == 0,
            "unexpected automatic kernel replacement during replay"
        );
        if self.variant.quantized() {
            ensure!(
                self.token.get() && self.switched.get() == 87,
                "expected exactly 87 quantized MLP projections"
            );
        }
        if self.variant.kernel().is_some() {
            ensure!(
                self.switched.get() == 218,
                "expected all single-row projections"
            );
        }
        if self.variant.attention().is_some() {
            ensure!(self.switched.get() == 22, "expected all attention layers");
        }
        let mut time = if self.variant.sampled() {
            let profile = self.cmd.finish_measured()?;
            let time = profile.command;
            self.probe.samples.borrow_mut().push(profile);
            time
        } else {
            self.cmd.finish()?
        };
        if matches!(
            self.variant,
            Variant::Int8 | Variant::Int8Counters | Variant::Int8Mamba
        ) {
            time.int8_mlp_calls = self.switched.get();
        }
        Ok(time)
    }
}

#[test]
fn distinguish_single_row_projections() {
    assert_eq!(projection(1536, crate::VOCAB as u32), "lm_head");
    assert_eq!(projection(1536, 5120), "mlp_gate_up");
    assert_eq!(projection(5120, 1536), "mlp_down");
    assert_eq!(projection(1536, 1536), "gemv");
}

#[test]
#[ignore = "requires an Apple GPU"]
fn prefetch_matches_online_softmax() -> Result<()> {
    check_prefetch(false)
}

#[test]
#[ignore = "requires Metal 4"]
fn int8_prefetch_matches_online_softmax() -> Result<()> {
    check_prefetch(true)
}

fn check_prefetch(int8: bool) -> Result<()> {
    objc2::rc::autoreleasepool(|_| {
        let engine = if int8 {
            Metal::blackbear_int8_prefetch()?
        } else {
            Metal::blackbear_prefetch(false)?
        };
        let mut seed = 29_u32;
        let mut random = |n: usize| {
            engine.upload(
                (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 8) as f32 / 2097152. - 4.
                    })
                    .collect(),
            )
        };
        let q = random(2048)?;
        let k = random(crate::MAX_CONTEXT * 256)?;
        let v = random(crate::MAX_CONTEXT * 256)?;
        let baseline = engine.zeros(2048)?;
        let candidate = engine.zeros(2048)?;
        if int8 {
            // A one-row prefill arrives as embeddings, without an ID.
            let cmd = engine.begin()?;
            cmd.op(
                Op::Attention { rows: 1, past: 8 },
                &[&candidate, &q, &k, &v],
            );
            ensure!(cmd.finish()?.prefetch_calls == 0, "prefetched an embedding");
        }
        for len in (1..=17).chain([
            31,
            32,
            33,
            63,
            64,
            127,
            128,
            129,
            255,
            256,
            257,
            1024,
            crate::MAX_CONTEXT,
        ]) {
            let cmd = engine.begin()?;
            let past = len - 1;
            cmd.dispatch("attention", [1, past, 0, 0], 512, &[&baseline, &q, &k, &v]);
            // The real graph sets this on Embed. Avoid allocating 87 matrices here.
            cmd.int8_token.set(int8);
            cmd.op(Op::Attention { rows: 1, past }, &[&candidate, &q, &k, &v]);
            let timing = cmd.finish()?;
            ensure!(timing.prefetch_calls == 1, "missed prefetch");
            let a = baseline.read(0..2048);
            let b = candidate.read(0..2048);
            ensure!(
                a.iter()
                    .zip(&b)
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                "different attention at {len} positions"
            );
        }
        Ok(())
    })
}
