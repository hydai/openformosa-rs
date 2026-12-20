//! D126. Extra FP16 copies for the four attention projections per layer.
//! Keep the original graph's binding order, including distinct K and V.
use super::*;
use crate::HIDDEN;

const SHAPES: [(usize, usize); 4] = [(HIDDEN, 2048), (HIDDEN, 256), (HIDDEN, 256), (2048, HIDDEN)];
const COUNT: usize = 22 * SHAPES.len();
const BYTES: usize = 22 * HIDDEN * (2048 + 256 + 256 + 2048) * 2;

pub(super) struct Packed {
    matrices: Vec<(NonNull<std::ffi::c_void>, Buffer)>,
}

impl Metal {
    pub(super) fn active_half_attention(&self) -> Option<&Packed> {
        #[cfg(test)]
        if let Some(probe) = &self.head_probe
            && !probe.use_attention.get()
        {
            return None;
        }
        self.half_attention.get()
    }

    pub(crate) fn pack_half_attention<'a>(
        &self,
        weights: impl Iterator<Item = &'a Buffer>,
    ) -> Result<()> {
        ensure!(
            self.int8.get().is_some()
                && self.half_head.get().is_none()
                && self.half_attention.get().is_none(),
            "expected plain INT8 MLP"
        );
        let required = 4_475_196_384 + mlp_int8::EXTRA_BYTES + BYTES;
        ensure!(
            self.device.recommendedMaxWorkingSetSize() >= required as u64,
            "insufficient Metal working set for FP16 attention projections"
        );
        let invalid = self.upload(vec![0.])?;
        let cmd = self.begin()?;
        let mut matrices = Vec::with_capacity(COUNT);
        let mut sources = std::collections::HashSet::new();
        for (i, src) in weights.enumerate() {
            let (inner, cols) = SHAPES[i % SHAPES.len()];
            let ptr = src.0.contents();
            ensure!(
                i < COUNT && sources.insert(ptr),
                "extra or aliased attention matrix"
            );
            let half = half_head::encode_half(&cmd, src, inner * cols, &invalid)?;
            matrices.push((ptr, half));
        }
        ensure!(
            matrices.len() == COUNT
                && matrices.iter().map(|(_, m)| m.0.length()).sum::<usize>() == BYTES,
            "incomplete FP16 attention weights"
        );
        cmd.finish()?;
        ensure!(
            invalid.read(0..1)[0].to_bits() == 0,
            "non-finite FP16 attention weight"
        );
        ensure!(
            self.half_attention.set(Packed { matrices }).is_ok(),
            "attention already packed"
        );
        Ok(())
    }
}

impl Packed {
    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        self.matrices.iter().map(|(_, w)| w.0.length()).sum()
    }

    pub(super) fn dispatch(
        &self,
        cmd: &Commands<'_>,
        inner: usize,
        cols: usize,
        offset: usize,
        b: &[&Buffer],
    ) {
        let index = cmd.half_attention_calls.get();
        let (src, half) = &self.matrices[index];
        assert_eq!((inner, cols), SHAPES[index % SHAPES.len()]);
        assert_eq!(b[2].0.contents(), *src);
        assert!(offset == 0 || (cols == 256 && offset.is_multiple_of(cols)));
        assert!(offset + cols <= b[0].0.length() / 4 && inner <= b[1].0.length() / 4);
        cmd.dispatch(
            "gemv_half_head",
            [1, inner, cols, offset],
            cols * 32,
            &[b[0], b[1], half],
        );
        cmd.half_attention_calls.set(index + 1);
    }
}

#[test]
#[ignore = "requires Metal 4"]
fn projections_and_kv_offsets() -> Result<()> {
    objc2::rc::autoreleasepool(|_| {
        let engine = Metal::blackbear_int8(true)?;
        let invalid = engine.upload(vec![0.])?;
        let cmd = engine.begin()?;
        let mut matrices = vec![];
        let mut inputs = vec![];
        for (i, (inner, cols)) in SHAPES.into_iter().enumerate() {
            // Halfway cases with opposite rounding directions, different for K and V.
            let cases = [
                (1. + 1. / 2048., 1.),
                (1. + 3. / 2048., 1. + 1. / 512.),
                (-1., -1.),
                (0., 0.),
            ];
            let v = (0..inner * cols).map(|j| cases[(j + j / 7 + i) % cases.len()]);
            let src = engine.upload(v.clone().map(|x| x.0).collect())?;
            let rounded = engine.upload(v.map(|x| x.1).collect())?;
            let half = half_head::encode_half(&cmd, &src, inner * cols, &invalid)?;
            matrices.push((src.0.contents(), half));
            inputs.push((src, rounded));
        }
        cmd.finish()?;
        assert_eq!(invalid.read(0..1)[0], 0.);
        let packed = Packed { matrices };
        let x = engine.upload((0..2048).map(|i| ((i % 23) as f32 - 11.) / 17.).collect())?;
        let cmd = engine.begin()?;
        let mut checks = vec![];
        for ((src, rounded), (inner, cols)) in inputs.iter().zip(SHAPES) {
            let offset = if cols == 256 { 3 * cols } else { 0 };
            let len = offset + cols + 4;
            let out = engine.upload(vec![-987.; len])?;
            let expected = engine.upload(vec![-987.; len])?;
            packed.dispatch(&cmd, inner, cols, offset, &[&out, &x, src]);
            cmd.dispatch(
                "gemv",
                [1, inner, cols, offset],
                cols * 32,
                &[&expected, &x, rounded],
            );
            checks.push((out, expected, offset, len));
        }
        assert_eq!(cmd.finish()?.half_attention_calls, 4);
        for (out, expected, offset, len) in checks {
            let got = out.read(0..len);
            assert_eq!(got, expected.read(0..len));
            assert!(
                got[..offset]
                    .iter()
                    .chain(&got[len - 4..])
                    .all(|x| *x == -987.)
            );
            assert!(got[offset..len - 4].iter().all(|x| *x != -987.));
        }
        Ok(())
    })
}
