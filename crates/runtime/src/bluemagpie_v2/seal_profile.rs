//! Optional serial wall intervals for a single complete AudioSeal application.
//! Inner operation counters overlap their enclosing stages. Never add them
//! to the stage sum or include any samples or activations in the receipt.
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::time::Instant;

#[derive(Debug, Serialize)]
pub struct SealStage {
    pub name: String,
    pub ms: f64,
    pub interval: Interval,
}

#[derive(Default, Debug, Serialize)]
pub struct SealDetail {
    pub residual_elu_ms: f64,
    pub residual_conv_ms: f64,
    pub lstm_input_ms: f64,
    pub lstm_hidden_ms: f64,
    pub lstm_gates_ms: f64,
}

#[derive(Default, Debug, Serialize)]
pub struct SealProfile {
    pub stages: Vec<SealStage>,
    pub cpu: SealCpu,
    pub detail: SealDetail,
    /// Time in generator.apply outside the instrumented worker stages.
    pub other_ms: f64,
}

// This isolated probe targets macOS. Sample both CPU clocks at every
// boundary. A thread interval is valid only between readings on that thread.
#[derive(Debug, Serialize, Default)]
pub struct Interval {
    pub wall_ns: u64,
    pub process_ns: u64,
    pub thread_ns: u64,
}

#[derive(Debug, Serialize, Default)]
pub struct SealCpu {
    pub install: Interval,
    pub worker: Interval,
    pub enter_ns: u64,
    pub return_ns: u64,
    pub enter_process_ns: u64,
    pub return_process_ns: u64,
}

pub(super) struct Stamp {
    wall: Instant,
    process: u64,
    thread: u64,
}

fn clock(id: libc::clockid_t) -> Result<u64> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is a valid, exclusively borrowed timespec for this call.
    if unsafe { libc::clock_gettime(id, &mut ts) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    ensure!(
        (0..1_000_000_000).contains(&ts.tv_nsec),
        "invalid CPU clock"
    );
    u64::try_from(ts.tv_sec)?
        .checked_mul(1_000_000_000)
        .and_then(|n| n.checked_add(ts.tv_nsec as u64))
        .context("CPU clock overflow")
}

impl Stamp {
    pub(super) fn now() -> Result<Self> {
        Ok(Self {
            process: clock(libc::CLOCK_PROCESS_CPUTIME_ID)?,
            thread: clock(libc::CLOCK_THREAD_CPUTIME_ID)?,
            wall: Instant::now(),
        })
    }

    fn wall_since(&self, start: &Self) -> Result<u64> {
        Ok(self
            .wall
            .checked_duration_since(start.wall)
            .context("wall clock reversed")?
            .as_nanos()
            .try_into()?)
    }

    fn process_since(&self, start: &Self) -> Result<u64> {
        self.process
            .checked_sub(start.process)
            .context("process clock reversed")
    }

    fn same_thread_since(&self, start: &Self) -> Result<Interval> {
        Ok(Interval {
            wall_ns: self.wall_since(start)?,
            process_ns: self.process_since(start)?,
            thread_ns: self
                .thread
                .checked_sub(start.thread)
                .context("thread clock reversed")?,
        })
    }
}

impl SealProfile {
    pub(super) fn record(
        &mut self,
        before: Stamp,
        entry: Stamp,
        trace: Vec<(String, Result<Stamp>)>,
        leave: Stamp,
        after: Stamp,
    ) -> Result<()> {
        self.cpu = SealCpu {
            install: after.same_thread_since(&before)?,
            worker: leave.same_thread_since(&entry)?,
            enter_ns: entry.wall_since(&before)?,
            return_ns: after.wall_since(&leave)?,
            enter_process_ns: entry.process_since(&before)?,
            return_process_ns: after.process_since(&leave)?,
        };
        let mut last = entry;
        self.stages.clear();
        for (name, end) in trace {
            let end = end?;
            let interval = end.same_thread_since(&last)?;
            self.stages.push(SealStage {
                name,
                ms: interval.wall_ns as f64 / 1e6,
                interval,
            });
            last = end;
        }
        leave.same_thread_since(&last)?;
        Ok(())
    }

    pub(crate) fn finish(&mut self, total_ms: f64) {
        self.other_ms = total_ms - self.stages.iter().map(|s| s.ms).sum::<f64>();
    }
}

#[inline]
pub(super) fn measure<T>(counter: Option<&mut f64>, work: impl FnOnce() -> T) -> T {
    let Some(ms) = counter else { return work() };
    let start = Instant::now();
    let result = work();
    *ms += start.elapsed().as_secs_f64() * 1000.;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn cpu_clocks_stay_on_their_own_threads() -> Result<()> {
        let t = Instant::now();
        let stamp = |ns, process, thread| Stamp {
            wall: t + Duration::from_nanos(ns),
            process,
            thread,
        };
        let mut p = SealProfile::default();
        p.record(
            stamp(0, 0, 100),
            stamp(10, 3, 4),
            vec![("mix".into(), Ok(stamp(31, 44, 15)))],
            stamp(40, 47, 18),
            stamp(50, 48, 101),
        )?;
        assert_eq!(p.cpu.install.thread_ns, 1);
        assert_eq!(p.cpu.worker.thread_ns, 14);
        assert_eq!(p.cpu.worker.process_ns, 44);
        assert_eq!(p.stages[0].interval.thread_ns, 11);
        assert_eq!(p.stages[0].interval.wall_ns, 21);
        assert_eq!(p.cpu.enter_ns + p.cpu.return_ns, 20);
        assert!(stamp(2, 1, 4).same_thread_since(&stamp(1, 2, 3)).is_err());
        assert!(stamp(2, 4, 1).same_thread_since(&stamp(1, 2, 3)).is_err());
        assert!(stamp(0, 4, 5).same_thread_since(&stamp(1, 2, 3)).is_err());
        Ok(())
    }

    #[test]
    fn cpu_clock_readings() -> Result<()> {
        let a = Stamp::now()?;
        let b = Stamp::now()?;
        b.same_thread_since(&a)?;
        Ok(())
    }
}
