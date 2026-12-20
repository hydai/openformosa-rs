//! D123. A separate copy of the tied output matrix for INT8 BlackBear only.
use super::*;
use crate::{HIDDEN, VOCAB};

pub(super) struct HalfHead {
    source: NonNull<std::ffi::c_void>,
    weights: Buffer,
}

// Share a single error flag and completion across all D126 matrices.
pub(super) fn encode_half(
    cmd: &Commands<'_>,
    src: &Buffer,
    n: usize,
    invalid: &Buffer,
) -> Result<Buffer> {
    ensure!(
        n > 0 && n.is_multiple_of(4) && src.0.length() == n * 4,
        "wrong FP16 matrix shape"
    );
    let weights = cmd.backend.zeros(n / 2)?;
    cmd.dispatch("pack_half_head", [0; 4], n / 4, &[&weights, src, invalid]);
    Ok(weights)
}

fn pack(engine: &Metal, src: &Buffer, cols: usize) -> Result<Buffer> {
    let invalid = engine.upload(vec![0.])?;
    let cmd = engine.begin()?;
    let weights = encode_half(&cmd, src, HIDDEN * cols, &invalid)?;
    cmd.finish()?;
    ensure!(
        invalid.read(0..1)[0].to_bits() == 0,
        "non-finite FP16 head weight"
    );
    Ok(weights)
}

impl Metal {
    pub(super) fn active_half_head(&self) -> Option<&HalfHead> {
        #[cfg(test)]
        if let Some(probe) = &self.head_probe
            && !probe.use_half.get()
        {
            return None;
        }
        self.half_head.get()
    }

    pub(crate) fn pack_half_head(&self, src: &Buffer) -> Result<()> {
        ensure!(
            self.int8.get().is_some()
                && self.half_head.get().is_none()
                && self.half_attention.get().is_none(),
            "expected INT8 MLP without a packed head"
        );
        let required = 4_475_196_384 + mlp_int8::EXTRA_BYTES + HIDDEN * VOCAB * 2;
        ensure!(
            self.device.recommendedMaxWorkingSetSize() >= required as u64,
            "insufficient Metal working set for the FP16 head"
        );
        let head = HalfHead {
            source: src.0.contents(),
            weights: pack(self, src, VOCAB)?,
        };
        ensure!(self.half_head.set(head).is_ok(), "head already packed");
        Ok(())
    }
}

#[cfg(test)]
#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProbeMode {
    #[default]
    Windows,
    Plain,
    Layers,
}

/// One handle per test decoder, attached after packing. C retains B's
/// buffers while reading the original FP32 matrix (D124) or matrices (D127).
#[cfg(test)]
#[derive(Default)]
pub(crate) struct HeadProbe {
    pub(crate) use_half: std::cell::Cell<bool>,
    pub(crate) use_attention: std::cell::Cell<bool>,
    pub(crate) use_prefetch: std::cell::Cell<bool>,
    pub(crate) mode: std::cell::Cell<ProbeMode>,
    pub(crate) attention_bytes: usize,
    // One synchronous command at a time. Defer copying the marks until
    // after the GPU has completed and the original timing is closed.
    marks: std::cell::RefCell<[f64; 32]>,
    pub(crate) encodes: std::cell::RefCell<Vec<[f64; 32]>>,
    pub(crate) windows: std::cell::RefCell<Vec<CommandWindow>>,
    pub(crate) packed_bytes: usize,
}

#[cfg(test)]
impl HeadProbe {
    pub(crate) fn attach(engine: &mut Metal) -> std::rc::Rc<Self> {
        let probe = std::rc::Rc::new(Self {
            packed_bytes: engine.half_head.get().map_or(0, |h| h.weights.0.length()),
            attention_bytes: engine.half_attention.get().map_or(0, |a| a.bytes()),
            ..Default::default()
        });
        engine.head_probe = Some(probe.clone());
        probe
    }

    // Relative to Commands::start, on the same clock as Timing::encode_ms.
    // 0 = encoder ready, 1..=30 = layer boundaries, 31 = before endEncoding.
    pub(super) fn mark(&self, index: usize, start: Instant) {
        if self.mode.get() == ProbeMode::Layers {
            let mut marks = self.marks.borrow_mut();
            if index == 0 {
                marks.fill(f64::NAN);
            }
            marks[index] = start.elapsed().as_secs_f64() * 1000.;
        }
    }

    pub(super) fn finish(&self, cmd: Commands<'_>) -> Result<Timing> {
        let token = usize::from(cmd.int8_token.get());
        let mode = self.mode.get();
        let mut window = None;
        self.mark(31, cmd.start);
        let timing = cmd.finish_with_window((mode != ProbeMode::Plain).then_some(&mut window))?;
        ensure!(
            timing.int8_mlp_calls == token * 87
                && timing.prefetch_calls == token * 22 * usize::from(self.use_prefetch.get())
                && timing.half_head_calls == token * usize::from(self.use_half.get())
                && timing.half_attention_calls
                    == token * 88 * usize::from(self.use_attention.get())
                && timing.tensor_dispatches == (1 - token) * 210,
            "unexpected prefill or token dispatches"
        );
        if mode != ProbeMode::Plain {
            self.windows
                .borrow_mut()
                .push(window.context("missing decoder window")?);
        }
        if mode == ProbeMode::Layers {
            let marks = *self.marks.borrow();
            ensure!(
                marks[0] >= 0.
                    && marks.windows(2).all(|w| w[0] <= w[1])
                    && marks[31] <= timing.encode_ms,
                "incomplete host encode trace"
            );
            self.encodes.borrow_mut().push(marks);
        }
        Ok(timing)
    }
}

impl HalfHead {
    pub(super) fn dispatch(&self, cmd: &Commands<'_>, b: &[&Buffer]) {
        assert_eq!(b[2].0.contents(), self.source);
        cmd.dispatch(
            "gemv_half_head",
            [1, HIDDEN, VOCAB, 0],
            VOCAB * 32,
            &[b[0], b[1], &self.weights],
        );
    }
}

#[test]
#[ignore = "requires Metal 4"]
fn half_head_matches_rounded_fp32() -> Result<()> {
    objc2::rc::autoreleasepool(|_| {
        let engine = Metal::blackbear_int8(true)?;
        // Halfway values on both sides of a mantissa with an odd low bit.
        let cases = [
            (0., 0.),
            (-1., -1.),
            (1. + 1. / 2048., 1.),
            (1. + 3. / 2048., 1. + 1. / 512.),
            (-1. + 1. / 4096., -1.),
            (65504., 65504.),
            (1. / 16384., 1. / 16384.),
        ];
        let cols = 8;
        let values = (0..HIDDEN * cols).map(|i| cases[i % cases.len()]);
        let src = engine.upload(values.clone().map(|p| p.0).collect())?;
        let rounded = engine.upload(values.map(|p| p.1).collect())?;
        let half = pack(&engine, &src, cols)?;
        ensure!(
            half.0.length() == HIDDEN * cols * 2,
            "incorrect FP16 allocation"
        );
        let out = engine.zeros(cols)?;
        let expected = engine.zeros(cols)?;
        // Read one coefficient per row before the full dot product, so
        // cancellation near the large coefficient cannot hide rounding errors.
        let mut unit = vec![0.; HIDDEN];
        unit[0] = 1.;
        let unit = engine.upload(unit)?;
        let cmd = engine.begin()?;
        cmd.dispatch(
            "gemv_half_head",
            [1, HIDDEN, cols, 0],
            cols * 32,
            &[&out, &unit, &half],
        );
        cmd.finish()?;
        for (col, actual) in out.read(0..cols).into_iter().enumerate() {
            assert_eq!(actual, cases[(col * HIDDEN) % cases.len()].1);
        }
        let x = engine.upload((0..HIDDEN).map(|i| ((i % 13) as f32 - 6.) / 19.).collect())?;
        let cmd = engine.begin()?;
        cmd.dispatch(
            "gemv_half_head",
            [1, HIDDEN, cols, 0],
            cols * 32,
            &[&out, &x, &half],
        );
        cmd.dispatch(
            "gemv",
            [1, HIDDEN, cols, 0],
            cols * 32,
            &[&expected, &x, &rounded],
        );
        cmd.finish()?;
        assert_eq!(out.read(0..cols), expected.read(0..cols));
        for bad in [65536., f32::INFINITY, f32::NAN] {
            let mut v = vec![0.; HIDDEN];
            v[HIDDEN - 1] = bad;
            assert!(pack(&engine, &engine.upload(v)?, 1).is_err());
        }
        Ok(())
    })
}
