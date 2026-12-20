//! Diagnostic Metal stage timestamps. One command buffer per measured step,
//! one encoder per recorded dispatch. Never use this schedule for A/B times.
use super::*;
use objc2_foundation::NSRange;
use std::{cell::RefCell, collections::BTreeMap};

// 36 flow blocks * 7 dispatches plus 8 transition and output operations.
// The test-only Barbet counter run needs 469 dispatches for one token.
const MAX_STAGES: usize = if cfg!(test) { 512 } else { 260 };
type Names = Vec<&'static str>;
pub(super) struct Counters {
    buffer: Handle<dyn MTLCounterSampleBuffer>,
    names: RefCell<Result<Names>>,
}

fn label(name: &'static str, p: [u32; 4]) -> &'static str {
    match (name, p[1], p[2]) {
        #[cfg(test)]
        ("gemv", inner, cols) if p[0] == 1 => super::decode_probe::projection(inner, cols),
        // For gemv_q8 the first parameter is the scale shift, not the row count.
        #[cfg(test)]
        ("gemv_q8", inner, cols) => super::decode_probe::projection(inner, cols),
        ("v2_flow_silu", 1024, 4096) => "ff_in_silu",
        ("tensor_gemm" | "v2_flow_gemm" | "gemm", 1024, 4096) => "ff_in",
        ("tensor_gemm" | "v2_flow_gemm" | "v2_flow_out" | "gemm", 4096, 1024) => "ff_out",
        ("tensor_gemm" | "gemm", 2048, 1024) => "down",
        ("tensor_gemm" | "gemm", 1024, 2048) => "up",
        ("gemm", 1024, 32) => "output",
        _ => name,
    }
}

pub(super) fn clock(device: &ProtocolObject<dyn MTLDevice>) -> (Instant, u64) {
    let (mut cpu, mut gpu) = (0, 0);
    let now = Instant::now();
    // SAFETY: two distinct, valid timestamp outputs live through this call.
    unsafe {
        device.sampleTimestamps_gpuTimestamp(NonNull::from(&mut cpu), NonNull::from(&mut gpu))
    };
    (now, gpu)
}

impl Counters {
    pub(super) fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        ensure!(
            device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary),
            "Metal stage timestamps unavailable"
        );
        let sets = device.counterSets().context("missing Metal counters")?;
        let set = sets
            .to_vec()
            .into_iter()
            .find(|s| s.name().to_string() == "timestamp")
            .context("missing Metal timestamp set")?;
        let descriptor = MTLCounterSampleBufferDescriptor::new();
        descriptor.setCounterSet(Some(&set));
        descriptor.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: bounded to the two timestamps per stage checked below.
        unsafe { descriptor.setSampleCount(MAX_STAGES * 2) };
        let buffer = device
            .newCounterSampleBufferWithDescriptor_error(&descriptor)
            .map_err(|e| anyhow!("cannot allocate Metal counters: {e}"))?;
        Ok(Self {
            buffer,
            names: RefCell::new(Ok(Vec::with_capacity(MAX_STAGES))),
        })
    }

    pub(super) fn record(
        &self,
        batch: &ProtocolObject<dyn MTLCommandBuffer>,
        name: &'static str,
        params: [u32; 4],
        run: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    ) {
        // Encoder::op is infallible. Latch the first failure and reject the
        // entire uncommitted batch at finish instead of returning partial data.
        let mut state = self.names.borrow_mut();
        let Ok(names) = &mut *state else { return };
        let start = names.len() * 2;
        if start + 1 >= self.buffer.sampleCount() {
            *state = Err(anyhow!("Metal stage counter capacity exceeded"));
            return;
        }
        let pass = MTLComputePassDescriptor::new();
        // SAFETY: slot 0 is the first compute counter attachment. Both indices
        // are inside the shared counter buffer and are only used once.
        unsafe {
            let slot = pass.sampleBufferAttachments().objectAtIndexedSubscript(0);
            slot.setSampleBuffer(Some(&self.buffer));
            slot.setStartOfEncoderSampleIndex(start);
            slot.setEndOfEncoderSampleIndex(start + 1);
        }
        let Some(encoder) = batch.computeCommandEncoderWithDescriptor(&pass) else {
            *state = Err(anyhow!("cannot encode Metal counter stage"));
            return;
        };
        run(&encoder);
        encoder.endEncoding();
        names.push(label(name, params));
    }

    pub(super) fn check(&self) -> Result<()> {
        let state = self.names.borrow();
        match &*state {
            Ok(names) => {
                ensure!(!names.is_empty(), "empty Metal counter batch");
                Ok(())
            }
            Err(e) => Err(anyhow!("{e:#}")),
        }
    }

    pub(super) fn resolve(
        self,
        start: (Instant, u64),
        end: (Instant, u64),
    ) -> Result<BTreeMap<&'static str, StageTime>> {
        let names = self.names.into_inner()?;
        let n = names.len() * 2;
        ensure!(
            end.1 > start.1 && n <= self.buffer.sampleCount(),
            "invalid Metal timestamp interval"
        );
        // SAFETY: all these entries have been written by the completed batch.
        let bytes = unsafe { self.buffer.resolveCounterRange(NSRange::new(0, n)) }
            .context("missing Metal timestamps")?
            .to_vec();
        ensure!(bytes.len() == 8 * n, "invalid Metal timestamp count");
        let ms_per_tick =
            end.0.duration_since(start.0).as_secs_f64() * 1000. / (end.1 - start.1) as f64;
        aggregate(&names, &bytes, ms_per_tick)
    }
}

fn aggregate(
    names: &[&'static str],
    bytes: &[u8],
    ms_per_tick: f64,
) -> Result<BTreeMap<&'static str, StageTime>> {
    ensure!(
        bytes.len() == names.len() * 16 && ms_per_tick.is_finite() && ms_per_tick > 0.,
        "invalid counter scale or length"
    );
    let mut stages = BTreeMap::new();
    for (&name, pair) in names.iter().zip(bytes.as_chunks::<16>().0) {
        let a = u64::from_ne_bytes(pair[..8].try_into().unwrap());
        let b = u64::from_ne_bytes(pair[8..].try_into().unwrap());
        ensure!(
            a != 0 && b != u64::MAX && b > a,
            "bad Metal interval for {name}: {a}..{b}"
        );
        let stage = stages.entry(name).or_insert_with(StageTime::default);
        stage.calls += 1;
        stage.gpu_ms += (b - a) as f64 * ms_per_tick;
    }
    Ok(stages)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn int8_counters_distinguish_the_two_mlp_shapes() {
        assert_eq!(label("gemv_q8", [3, 1536, 5120, 0]), "mlp_gate_up");
        assert_eq!(label("gemv_q8", [3, 5120, 1536, 0]), "mlp_down");
        assert_eq!(label("gemv", [3, 1536, 5120, 0]), "gemv");
    }

    #[test]
    fn timestamps_validate_pairs_and_merge_only_same_projection() {
        let bytes = |v: &[u64]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<_>>();
        assert_eq!(label("v2_flow_out", [16, 4096, 1024, 0]), "ff_out");
        let names = [
            label("tensor_gemm", [192, 1024, 4096, 0]),
            label("v2_flow_gemm", [48, 4096, 1024, 0]),
            "ff_in",
        ];
        let r = aggregate(&names, &bytes(&[10, 14, 17, 22, 25, 31]), 0.125).unwrap();
        assert_eq!(r["ff_in"].calls, 2);
        assert_eq!(r["ff_in"].gpu_ms, 1.25);
        assert_eq!(r["ff_out"].gpu_ms, 0.625);
        for bad in [&[0, 1][..], &[4, 3], &[4, 4], &[4, u64::MAX], &[1]] {
            assert!(aggregate(&["x"], &bytes(bad), 1.).is_err());
        }
    }
}
