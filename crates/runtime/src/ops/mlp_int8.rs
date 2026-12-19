//! Additional, opt-in INT8 storage for the 87 MLP matrices. The parent
//! graph retains the original FP32 allocations for prefills and controls.
use super::*;

const ELEMENTS: usize = 1536 * 5120;
pub(super) const EXTRA_BYTES: usize = 87 * ELEMENTS * (32 + 4) / 32;

struct Matrix {
    codes: Buffer,
    scales: Buffer,
}

#[derive(Clone, Copy)]
pub(super) enum Format {
    Int8,
    #[cfg(test)]
    WideInt8,
    #[cfg(test)]
    Int4,
}

impl Format {
    fn group(self) -> usize {
        match self {
            #[cfg(test)]
            Self::WideInt8 => 128,
            _ => 32,
        }
    }

    fn codes_per_byte(self) -> usize {
        match self {
            #[cfg(test)]
            Self::Int4 => 2,
            _ => 1,
        }
    }

    // One SIMD lane consumes a float4. Convert that vector index into a scale index.
    fn shift(self) -> usize {
        (self.group() / 4).trailing_zeros() as usize
    }
}

impl Matrix {
    fn pack(cmd: &Commands<'_>, src: &Buffer, format: Format) -> Result<Self> {
        let group = format.group();
        let bytes = src.0.length();
        ensure!(bytes.is_multiple_of(128 * 4), "invalid weight shape");
        let n = bytes / 4;
        let codes = cmd.backend.zeros(n / 4 / format.codes_per_byte())?;
        let scales = cmd.backend.zeros(n / group)?;
        cmd.dispatch(
            if format.codes_per_byte() == 2 {
                "pack_q4"
            } else {
                "pack_q8"
            },
            [group, 0, 0, 0],
            n / group * 32,
            &[&codes, &scales, src],
        );
        Ok(Self { codes, scales })
    }

    #[cfg(test)]
    fn expand(&self, cmd: &Commands<'_>, dst: &Buffer, format: Format) {
        let n = self.codes.0.length() * format.codes_per_byte();
        assert_eq!(dst.0.length(), n * 4);
        cmd.dispatch(
            if format.codes_per_byte() == 2 {
                "expand_q4"
            } else {
                "expand_q8"
            },
            [format.shift(), 0, 0, 0],
            n / 4,
            &[dst, &self.codes, &self.scales],
        );
    }
}

pub(super) struct Packed {
    format: Format,
    // Shared Metal allocations are stable throughout this graph's lifetime.
    // Keys are identities only, never dereferenced.
    matrices: HashMap<NonNull<std::ffi::c_void>, Matrix>,
}

impl Packed {
    pub(super) fn dispatch(
        &self,
        cmd: &Commands<'_>,
        inner: usize,
        cols: usize,
        offset: usize,
        b: &[&Buffer],
    ) {
        let mat = &self.matrices[&b[2].0.contents()];
        assert!(inner.is_multiple_of(self.format.group()));
        assert_eq!(
            mat.codes.0.length() * self.format.codes_per_byte(),
            inner * cols
        );
        assert_eq!(
            mat.scales.0.length(),
            inner * cols / self.format.group() * 4
        );
        cmd.dispatch(
            if self.format.codes_per_byte() == 2 {
                "gemv_q4"
            } else {
                "gemv_q8"
            },
            [self.format.shift(), inner, cols, offset],
            cols * 32,
            &[b[0], b[1], &mat.codes, &mat.scales],
        );
    }

    pub(super) fn build<'a>(
        engine: &Metal,
        weights: impl Iterator<Item = &'a Buffer>,
        format: Format,
    ) -> Result<(Self, Timing)> {
        let cmd = engine.begin()?;
        let mut matrices = HashMap::new();
        for src in weights {
            ensure!(src.0.length() == ELEMENTS * 4, "not an MLP matrix");
            let mat = Matrix::pack(&cmd, src, format)?;
            ensure!(
                matrices.insert(src.0.contents(), mat).is_none(),
                "aliased MLP"
            );
        }
        ensure!(matrices.len() == 87, "missing MLP weights");
        let timing = cmd.finish()?;
        Ok((Self { format, matrices }, timing))
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        self.matrices
            .values()
            .map(|m| m.codes.0.length() + m.scales.0.length())
            .sum()
    }

    // One scratch matrix reused 87 times. This is an alternative bandwidth
    // experiment, not a time to subtract from the fused GEMV path.
    #[cfg(test)]
    pub(super) fn expansion_times(&self, engine: &Metal) -> Result<Vec<f64>> {
        let dst = engine.zeros(ELEMENTS)?;
        let mut times = vec![];
        for round in 0..6 {
            let cmd = engine.begin()?;
            for mat in self.matrices.values() {
                mat.expand(&cmd, &dst, self.format);
            }
            let duration = cmd.finish()?.gpu_ms;
            if round > 0 {
                times.push(duration);
            }
        }
        Ok(times)
    }
}

impl Metal {
    pub(crate) fn pack_int8<'a>(&self, weights: impl Iterator<Item = &'a Buffer>) -> Result<()> {
        ensure!(
            self.pipelines.contains_key("pack_q8"),
            "INT8 pipeline unavailable"
        );
        let (packed, _) = Packed::build(self, weights, Format::Int8)?;
        ensure!(self.int8.set(packed).is_ok(), "MLP already compressed");
        Ok(())
    }
}

#[test]
#[ignore = "requires Metal 4"]
fn packed_gemv_matches_expanded_weights() -> Result<()> {
    objc2::rc::autoreleasepool(|_| {
        let engine = &Metal::blackbear_int8(true)?;
        for format in [Format::Int8, Format::WideInt8, Format::Int4] {
            let group = format.group();
            let limit = if matches!(format, Format::Int4) {
                7.
            } else {
                127.
            };
            for (inner, cols) in [(1536, 8), (5120, 4)] {
                let n = inner * cols;
                let values: Vec<_> = (0..n)
                    .map(|i| {
                        let factor = (i / group % 9) as f32;
                        factor
                            * match i % group {
                                0 => -limit,
                                1 => limit,
                                2 => 1.5,
                                3 => -1.5,
                                _ => (i % 13) as f32 - 6.25,
                            }
                    })
                    .collect();
                let src = engine.upload(values.clone())?;
                let input =
                    engine.upload((0..inner).map(|k| (k % 17) as f32 * 0.03 - 0.2).collect())?;
                let expanded = engine.zeros(n)?;
                let out = engine.zeros(cols + 2)?;
                let reference = engine.zeros(cols + 2)?;
                let cmd = engine.begin()?;
                let mat = Matrix::pack(&cmd, &src, format)?;
                mat.expand(&cmd, &expanded, format);
                let packed = Packed {
                    format,
                    matrices: HashMap::from([(src.0.contents(), mat)]),
                };
                packed.dispatch(&cmd, inner, cols, 1, &[&out, &input, &src]);
                cmd.dispatch(
                    "gemv",
                    [1, inner, cols, 1],
                    cols * 32,
                    &[&reference, &input, &expanded],
                );
                cmd.finish()?;
                for (i, x) in expanded.read(0..n).into_iter().enumerate() {
                    let scale = (i / group % 9) as f32;
                    let expected = if scale == 0. {
                        0.
                    } else {
                        (values[i] / scale).round() * scale
                    };
                    ensure!(x == expected, "group {group} at {i}: {x} != {expected}");
                }
                let result = out.read(0..cols + 2);
                ensure!(
                    result[0] == 0.
                        && result[cols + 1] == 0.
                        && result[1..=cols].iter().any(|&x| x != 0.)
                        && result == reference.read(0..cols + 2),
                    "fused mismatch"
                );
            }
        }
        Ok(())
    })
}
