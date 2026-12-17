//! Sequential host intervals until just before the worker sends its first reply.
use anyhow::{Result, ensure};
use serde_json::{Map, Value, json};
use std::time::{Duration, Instant};

pub(super) struct Startup {
    start: Instant,
    previous: Duration,
    times: Map<String, Value>,
    preload: Option<(Duration, Duration)>,
}

impl Startup {
    pub(super) fn new() -> Self {
        Self {
            start: Instant::now(),
            previous: Duration::ZERO,
            times: Map::new(),
            preload: None,
        }
    }

    // Only the verified snapshot crosses threads. The main callback can
    // return non-Send objects such as Metal engines or an acoustic graph.
    pub(super) fn alongside<T: Send, M>(
        &mut self,
        prepare: impl FnOnce() -> Result<T> + Send,
        main: impl FnOnce(&mut Self) -> Result<M>,
    ) -> Result<(M, T)> {
        let clock = self.start;
        std::thread::scope(|scope| {
            let task = std::thread::Builder::new()
                .name("v2-encoder".into())
                .spawn_scoped(scope, move || {
                    let start = clock.elapsed();
                    let weights = prepare()?;
                    Ok::<_, anyhow::Error>((weights, start, clock.elapsed()))
                })?;
            let speech = main(self);
            // Join even when speech loading failed. Keep the first error
            // from the serial loader when both branches reject their input.
            let result = task.join();
            let speech = speech?;
            let (weights, start, end) =
                result.map_err(|_| anyhow::anyhow!("V2 encoder loader panicked"))??;
            self.mark("encoder_join")?;
            self.preload = Some((start, end));
            Ok((speech, weights))
        })
    }

    pub(super) fn mark(&mut self, name: &str) -> Result<()> {
        self.split(name, &[])
    }

    // Inner measurements are disjoint parts of this interval. Attribute any
    // setup and finalization overhead to the containing stage, exactly once.
    pub(super) fn split(&mut self, name: &str, parts: &[(&str, Duration)]) -> Result<()> {
        let elapsed = self.start.elapsed();
        let mut rest = elapsed - self.previous;
        self.previous = elapsed;
        for &(key, time) in parts {
            ensure!(time <= rest, "invalid startup interval {key}");
            rest -= time;
            self.insert(key, time)?;
        }
        self.insert(name, rest)
    }

    fn insert(&mut self, name: &str, time: Duration) -> Result<()> {
        let value = json!(u64::try_from(time.as_nanos())?);
        ensure!(
            self.times.insert(name.into(), value).is_none(),
            "duplicate startup interval {name}"
        );
        Ok(())
    }

    pub(super) fn finish(mut self, info: &mut Value) -> Result<()> {
        info["startup_peak_rss_bytes"] = json!(super::rss::peak_rss_bytes());
        if let Some((start, end)) = self.preload {
            // Offsets from main entry. These overlap the sequential intervals
            // below and must never be included in their sum a second time.
            info["encoder_preload_ns"] = json!({
                "start": u64::try_from(start.as_nanos())?,
                "end": u64::try_from(end.as_nanos())?,
            });
        }
        self.mark("ready")?;
        info["load_ms"] = json!(self.previous.as_secs_f64() * 1000.);
        info["startup_ns"] = Value::Object(self.times);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_intervals_are_not_counted_twice() {
        let mut stages = Startup::new();
        stages.mark("pku").unwrap();
        stages.start -= Duration::from_millis(7);
        stages
            .split(
                "network",
                &[
                    ("metal", Duration::from_millis(3)),
                    ("file", Duration::from_millis(2)),
                ],
            )
            .unwrap();
        let mut info = json!({});
        stages.finish(&mut info).unwrap();
        let table = info["startup_ns"].as_object().unwrap();
        let total: u64 = table.values().map(|v| v.as_u64().unwrap()).sum();
        assert_eq!(info["startup_ns"]["metal"], 3_000_000);
        assert!(info["startup_ns"]["network"].as_u64().unwrap() >= 2_000_000);
        assert_eq!(
            total,
            (info["load_ms"].as_f64().unwrap() * 1e6).round() as u64
        );
    }

    #[test]
    fn preload_overlaps_but_is_not_counted_twice() -> Result<()> {
        let gate = std::sync::Barrier::new(2);
        let mut stages = Startup::new();
        stages.mark("prefix")?;
        let (main, weights) = stages.alongside(
            || {
                gate.wait();
                Ok(std::thread::current().id())
            },
            |startup| {
                gate.wait();
                startup.mark("speech")?;
                Ok(std::rc::Rc::new(std::thread::current().id()))
            },
        )?;
        assert_eq!(*main, std::thread::current().id());
        assert_ne!(*main, weights);
        let mut info = json!({});
        stages.finish(&mut info)?;
        let table = info["startup_ns"].as_object().unwrap();
        let total: u64 = table.values().map(|v| v.as_u64().unwrap()).sum();
        let bg = &info["encoder_preload_ns"];
        assert!(bg["start"].as_u64().unwrap() >= table["prefix"].as_u64().unwrap());
        assert!(bg["end"].as_u64().unwrap() <= total - table["ready"].as_u64().unwrap());
        assert!(table.contains_key("encoder_join") && !table.contains_key("encoder_artifact"));
        assert_eq!(
            total,
            (info["load_ms"].as_f64().unwrap() * 1e6).round() as u64
        );
        Ok(())
    }

    #[test]
    fn both_branches_finish_before_reporting_the_serial_error() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let complete = AtomicBool::new(false);
        let mut stages = Startup::new();
        let result: Result<((), ())> = stages.alongside(
            || {
                complete.store(true, Ordering::Release);
                anyhow::bail!("bad encoder")
            },
            |_| anyhow::bail!("bad speech"),
        );
        assert_eq!(result.unwrap_err().to_string(), "bad speech");
        assert!(complete.load(Ordering::Acquire));
        assert!(stages.preload.is_none());
    }

    #[test]
    fn failed_or_panicking_preload_cannot_report_ready() {
        for panic in [false, true] {
            let mut stages = Startup::new();
            let result: Result<((), ())> = stages.alongside(
                || {
                    assert!(!panic, "simulated loader panic");
                    anyhow::bail!("bad weights")
                },
                |_| Ok(()),
            );
            let expected = if panic {
                "V2 encoder loader panicked"
            } else {
                "bad weights"
            };
            assert_eq!(result.unwrap_err().to_string(), expected);
            assert!(stages.preload.is_none());
        }
    }

    #[test]
    fn invalid_timing_is_rejected() {
        let mut stages = Startup::new();
        stages.mark("pku").unwrap();
        assert!(stages.mark("pku").is_err());
        assert!(
            stages
                .split("network", &[("metal", Duration::MAX)])
                .is_err()
        );
    }
}
