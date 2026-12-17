//! A batch-relative clock shared by the V2 encoder and renderer. Both issue
//! blocking commands on the inference thread, even with CPU voice overlap.
//! Never publish the host's absolute uptime or keep a preceding request here.
use anyhow::{Result, ensure};
use std::cell::Cell;

/// Boundaries of one successful synthesis, relative to its MetalBatchClock.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct MetalInterval {
    pub commands: usize,
    pub begin_ms: f64,
    pub first_submit_ms: f64,
    pub first_gpu_start_ms: f64,
    pub first_gpu_end_ms: f64,
    pub last_gpu_end_ms: f64,
    pub end_ms: f64,
}

#[derive(Clone, Copy)]
struct Span {
    begin: f64,
    commands: usize,
    first: (f64, f64, f64),
    last: f64,
}

impl Span {
    fn new(begin: f64) -> Self {
        Self {
            begin,
            commands: 0,
            first: (0., 0., 0.),
            last: begin,
        }
    }

    #[cfg(any(target_os = "macos", test))]
    fn push(&mut self, submit: f64, gpu_start: f64, gpu_end: f64) -> Result<()> {
        ensure!(
            self.last <= submit
                && submit <= gpu_start
                && gpu_start < gpu_end
                && gpu_end.is_finite(),
            "invalid cross-command timestamps"
        );
        if self.commands == 0 {
            self.first = (submit, gpu_start, gpu_end);
        }
        self.commands += 1;
        self.last = gpu_end;
        Ok(())
    }

    fn finish(self, epoch: f64, end: f64) -> Result<MetalInterval> {
        ensure!(self.commands > 0, "no Metal commands in profiled request");
        ensure!(
            0. < epoch && epoch <= self.begin && self.last <= end && end.is_finite(),
            "invalid batch clock"
        );
        let ms = |t: f64| (t - epoch) * 1000.;
        Ok(MetalInterval {
            commands: self.commands,
            begin_ms: ms(self.begin),
            first_submit_ms: ms(self.first.0),
            first_gpu_start_ms: ms(self.first.1),
            first_gpu_end_ms: ms(self.first.2),
            last_gpu_end_ms: ms(self.last),
            end_ms: ms(end),
        })
    }
}

// Each engine has its own queue. One scope captures all of them without
// handing a mutable reference across the different models or CPU workers.
thread_local! {
    static ACTIVE: Cell<Option<Span>> = const { Cell::new(None) };
}

struct Capture;

impl Capture {
    fn start(begin: f64) -> Result<Self> {
        ensure!(ACTIVE.get().is_none(), "nested Metal interval capture");
        ACTIVE.set(Some(Span::new(begin)));
        Ok(Self)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        ACTIVE.set(None);
    }
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn active() -> bool {
    ACTIVE.get().is_some()
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn record(submit: f64, gpu_start: f64, gpu_end: f64) -> Result<()> {
    let mut span = ACTIVE
        .get()
        .ok_or_else(|| anyhow::anyhow!("missing Metal interval capture"))?;
    span.push(submit, gpu_start, gpu_end)?;
    ACTIVE.set(Some(span));
    Ok(())
}

fn now() -> Result<f64> {
    #[cfg(target_os = "macos")]
    {
        let t = super::metal::uptime();
        ensure!(t > 0. && t.is_finite(), "Metal batch clock unavailable");
        Ok(t)
    }
    #[cfg(not(target_os = "macos"))]
    anyhow::bail!("Metal interval profiling requires macOS")
}

/// Create once per batch. Only adjacent successful requests measured with
/// the same clock and no intervening work can be compared.
pub struct MetalBatchClock(f64);

impl MetalBatchClock {
    pub fn new() -> Result<Self> {
        Ok(Self(now()?))
    }

    /// Capture synchronous Metal work on the calling thread. Failed or
    /// unwinding calls leave no endpoints for a later request to inherit.
    pub fn measure<T>(&self, synthesize: impl FnOnce() -> Result<T>) -> Result<(T, MetalInterval)> {
        let _capture = Capture::start(now()?)?;
        let value = synthesize()?;
        let end = now()?;
        let span = ACTIVE.get().expect("capture guard is live");
        Ok((value, span.finish(self.0, end)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_rebases_and_keeps_both_ends() -> Result<()> {
        let mut x = Span::new(101.);
        x.push(102., 103., 104.)?;
        x.push(105., 106., 107.)?;
        let a = x.finish(100., 108.)?;
        assert_eq!(a.commands, 2);
        assert_eq!(a.begin_ms, 1000.);
        assert_eq!(a.first_gpu_start_ms, 3000.);
        assert_eq!(a.first_gpu_end_ms, 4000.);
        assert_eq!(a.last_gpu_end_ms, 7000.);
        assert_eq!(a.end_ms, 8000.);
        let mut y = Span::new(109.);
        y.push(110., 111., 112.)?;
        let b = y.finish(100., 113.)?;
        assert_eq!(b.first_submit_ms - a.last_gpu_end_ms, 3000.);
        assert_eq!(b.first_gpu_end_ms, b.last_gpu_end_ms);
        Ok(())
    }

    #[test]
    fn invalid_clock_never_emits_an_interval() -> Result<()> {
        let mut x = Span::new(2.);
        assert!(x.finish(1., 3.).is_err());
        x.push(2., 3., 4.)?;
        for t in [
            (3., 5., 6.),
            (5., 4., 6.),
            (5., 6., 6.),
            (5., 6., f64::INFINITY),
            (5., f64::NAN, 7.),
        ] {
            assert!(x.push(t.0, t.1, t.2).is_err());
        }
        for (epoch, end) in [(0., 5.), (3., 5.), (1., 3.), (1., f64::NAN)] {
            assert!(x.finish(epoch, end).is_err());
        }
        Ok(())
    }

    #[test]
    fn capture_is_scoped_to_one_thread_and_resets_on_error() -> Result<()> {
        let fail = || -> Result<()> {
            let _capture = Capture::start(1.)?;
            assert!(active());
            assert!(Capture::start(1.).is_err());
            assert!(!std::thread::spawn(active).join().unwrap());
            record(2., 3., 4.)?;
            anyhow::bail!("failed request")
        };
        assert!(fail().is_err());
        assert!(!active());
        let _next = Capture::start(5.)?;
        assert_eq!(ACTIVE.get().unwrap().commands, 0);
        Ok(())
    }
}
