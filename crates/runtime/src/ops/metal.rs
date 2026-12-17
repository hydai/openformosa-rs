//! Metal resources are private to this module. Commands complete synchronously
//! before a session can read, reset or release its shared storage.
use super::*;
use anyhow::{Context, anyhow, ensure};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{collections::HashMap, ptr::NonNull, time::Instant};

type Handle<T> = Retained<ProtocolObject<T>>;
pub(crate) struct Metal {
    device: Handle<dyn MTLDevice>,
    queue: Handle<dyn MTLCommandQueue>,
    pipelines: HashMap<&'static str, Handle<dyn MTLComputePipelineState>>,
}

pub(crate) struct Buffer(Handle<dyn MTLBuffer>);
pub(crate) struct Commands<'a> {
    backend: &'a Metal,
    batch: Handle<dyn MTLCommandBuffer>,
    encoder: Handle<dyn MTLComputeCommandEncoder>,
    start: Instant,
}

impl Metal {
    pub(crate) fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("Metal device unavailable")?;
        ensure!(
            device.hasUnifiedMemory() && device.supportsFamily(MTLGPUFamily::Apple7),
            "need Apple7 or newer unified memory GPU"
        );
        ensure!(
            device.recommendedMaxWorkingSetSize() >= 4_475_196_384,
            "insufficient Metal working set"
        );
        let queue = device
            .newCommandQueue()
            .context("Metal command queue creation failed")?;
        let options = MTLCompileOptions::new();
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let source = NSString::from_str(include_str!("barbet.metal"));
        let lib = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| anyhow!("barbet.metal: {e}"))?;
        let mut pipelines = HashMap::new();
        for name in [
            "embed",
            "gemm",
            "gemv",
            "rms",
            "rotary",
            "attention",
            "conv",
            "scan",
            "swiglu",
            "residual",
            "last_row",
        ] {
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
        Ok(Self {
            device,
            queue,
            pipelines,
        })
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
    fn begin(&self) -> Result<Commands<'_>> {
        let start = Instant::now();
        let batch = self
            .queue
            .commandBuffer()
            .context("cannot create command buffer")?;
        let encoder = batch
            .computeCommandEncoder()
            .context("cannot create compute encoder")?;
        Ok(Commands {
            backend: self,
            batch,
            encoder,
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
    fn op(&self, op: Op, b: &[&Buffer]) {
        // All non-matrix grids are exact multiples of 128 threads except for
        // small norms and paired Q/K, for which one SIMD group is sufficient.
        let (name, params, threads) = match op {
            Op::Embed { rows } => ("embed", [0; 4], rows * 1536),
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
            Op::Last { offset } => ("last_row", [offset, 0, 0, 0], 1536),
        };
        let (grid, group) = if name == "gemm" {
            (size(params[2] / 32, params[0] / 16), size(32, 1))
        } else {
            let width = if threads % 128 == 0 { 128 } else { 32 };
            assert!(threads.is_multiple_of(width));
            (size(threads / width, 1), size(width, 1))
        };
        let params = params.map(|v| u32::try_from(v).unwrap());
        self.encoder
            .setComputePipelineState(&self.backend.pipelines[name]);
        // SAFETY: fixed graph bindings 0..=8 have the layout in barbet.metal.
        // Slot 9 is an inline uint4 copied by Metal. The command buffer retains
        // every MTLBuffer until completion. All offsets above count float elements.
        unsafe {
            for (i, buf) in b.iter().enumerate() {
                self.encoder.setBuffer_offset_atIndex(Some(&buf.0), 0, i);
            }
            self.encoder
                .setBytes_length_atIndex(NonNull::from(&params).cast(), 16, 9);
        }
        self.encoder
            .dispatchThreadgroups_threadsPerThreadgroup(grid, group);
    }
    fn finish(self) -> Result<Timing> {
        self.encoder.endEncoding();
        let encode_ms = self.start.elapsed().as_secs_f64() * 1000.;
        let submit = Instant::now();
        self.batch.commit();
        self.batch.waitUntilCompleted();
        let wait_ms = submit.elapsed().as_secs_f64() * 1000.;
        ensure!(
            self.batch.status() == MTLCommandBufferStatus::Completed,
            "Metal command failed: {:?}",
            self.batch.error()
        );
        let gpu_ms = (self.batch.GPUEndTime() - self.batch.GPUStartTime()) * 1000.;
        Ok(Timing {
            encode_ms,
            wait_ms,
            gpu_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cpu::Cpu;
    #[test]
    #[ignore = "requires Metal and unified memory"]
    fn operator_parity() -> Result<()> {
        let metal = Metal::new()?;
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
