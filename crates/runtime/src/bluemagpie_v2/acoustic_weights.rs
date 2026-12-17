//! Verified FP32 files. Only the decoder's read-only mapping and its checked
//! index may cross threads. All parameter transforms and uploads stay local.
use crate::artifact::{Dtype, Index, parse};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use serde_json::Value;
use std::{fs::File, path::Path, time::Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecoderMode {
    Sequential,
    Preload,
}

#[derive(Default, Debug, serde::Serialize)]
pub struct FileLoad {
    pub bytes: usize,
    pub tensors: usize,
    pub map_ns: u128,
    pub hash_ns: u128,
    pub index_ns: u128,
    pub convert_ns: u128,
    pub reorder_ns: u128,
    pub transposes: usize,
    pub uploads: usize,
    pub upload_ns: u128,
}

#[derive(Default, Debug, serde::Serialize)]
pub struct SpeechLoad {
    pub renderer: FileLoad,
    pub decoder: FileLoad,
    /// From just before the optional spawn to completion of renderer loading.
    pub renderer_ns: u128,
    /// Offsets on the same clock as renderer_ns, never added to worker time.
    pub preload_ns: Option<[u128; 2]>,
    pub join_ns: u128,
    /// Final folded mask upload follows decoder loading on the main thread.
    pub mask_ns: u128,
}

pub(super) struct Checked {
    map: Mmap,
    start: usize,
    index: Index,
    load: FileLoad,
}

impl Checked {
    pub(super) fn open(dir: &Path, name: &str, entry: &Value) -> Result<Self> {
        let begin = Instant::now();
        let file = File::open(dir.join(name)).with_context(|| format!("missing {name}"))?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && meta.len() == entry["bytes"],
            "unexpected {name} length"
        );
        // SAFETY: the pinned snapshots must stay immutable until loading ends.
        let map = unsafe { Mmap::map(&file)? };
        let mapped = Instant::now();
        ensure!(
            crate::sha256(&map) == entry["sha256"],
            "{name} SHA-256 mismatch"
        );
        let hashed = Instant::now();
        let (start, index) = parse(&map)?;
        for (key, info) in &index {
            ensure!(info.dtype == Dtype::F32, "expected FP32 {key}");
        }
        let load = FileLoad {
            bytes: map.len(),
            tensors: index.len(),
            map_ns: (mapped - begin).as_nanos(),
            hash_ns: (hashed - mapped).as_nanos(),
            index_ns: hashed.elapsed().as_nanos(),
            ..Default::default()
        };
        Ok(Self {
            map,
            start,
            index,
            load,
        })
    }

    pub(super) fn visit(
        mut self,
        mut insert: impl FnMut(&str, Vec<f32>, &mut FileLoad) -> Result<()>,
    ) -> Result<FileLoad> {
        for (key, info) in self.index {
            let [lo, hi] = info.data_offsets;
            let clock = Instant::now();
            let values = self.map[self.start + lo..self.start + hi]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect();
            self.load.convert_ns += clock.elapsed().as_nanos();
            insert(&key, values, &mut self.load)?;
        }
        Ok(self.load)
    }
}

pub(super) fn read_weights(
    dir: &Path,
    name: &str,
    entry: &Value,
    mut load: impl FnMut(&str, Vec<f32>) -> Result<()>,
) -> Result<()> {
    Checked::open(dir, name, entry)?.visit(|key, data, _| load(key, data))?;
    Ok(())
}

impl SpeechLoad {
    // The renderer callback may capture thread-bound Metal state. Join on
    // either outcome, preserving the same error order as sequential loading.
    pub(super) fn prepare<T: Send>(
        &mut self,
        mode: DecoderMode,
        renderer: impl FnOnce() -> Result<FileLoad>,
        decoder: impl FnOnce() -> Result<T> + Send,
    ) -> Result<(T, Instant)> {
        let clock = Instant::now();
        if mode == DecoderMode::Sequential {
            self.renderer = renderer()?;
            let split = Instant::now();
            self.renderer_ns = (split - clock).as_nanos();
            return Ok((decoder()?, split));
        }
        std::thread::scope(|scope| {
            let job = std::thread::Builder::new()
                .name("v2-decoder".into())
                .spawn_scoped(scope, move || {
                    let start = clock.elapsed().as_nanos();
                    let weights = decoder()?;
                    Ok::<_, anyhow::Error>((weights, [start, clock.elapsed().as_nanos()]))
                })?;
            let result = renderer();
            let split = Instant::now();
            let background = job.join();
            self.join_ns = split.elapsed().as_nanos();
            self.renderer_ns = (split - clock).as_nanos();
            self.renderer = result?;
            let (weights, interval) =
                background.map_err(|_| anyhow::anyhow!("V2 decoder loader panicked"))??;
            self.preload_ns = Some(interval);
            Ok((weights, split))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::Cell,
        rc::Rc,
        sync::{
            Barrier,
            atomic::{AtomicBool, Ordering},
        },
        thread,
    };

    #[test]
    fn only_the_mapping_job_leaves_the_caller() -> Result<()> {
        let gate = Barrier::new(2);
        let main = thread::current().id();
        let local = Rc::new(Cell::new(false));
        let mut info = SpeechLoad::default();
        let (other, _) = info.prepare(
            DecoderMode::Preload,
            || {
                assert_eq!(thread::current().id(), main);
                local.set(true);
                gate.wait();
                Ok(FileLoad::default())
            },
            || {
                gate.wait();
                Ok(thread::current().id())
            },
        )?;
        assert!(local.get());
        assert_ne!(main, other);
        let [start, end] = info.preload_ns.unwrap();
        assert!(
            start <= info.renderer_ns && start <= end && end <= info.renderer_ns + info.join_ns
        );
        Ok(())
    }

    #[test]
    fn sequential_stops_before_opening_the_decoder() {
        let mut info = SpeechLoad::default();
        let err = info
            .prepare::<()>(
                DecoderMode::Sequential,
                || anyhow::bail!("renderer"),
                || panic!("unexpected decoder load"),
            )
            .unwrap_err();
        assert_eq!(err.to_string(), "renderer");
        assert!(info.preload_ns.is_none());
    }

    #[test]
    fn failed_renderer_still_joins_and_wins_over_failed_decoder() {
        let finished = AtomicBool::new(false);
        let mut info = SpeechLoad::default();
        let err = info
            .prepare::<()>(
                DecoderMode::Preload,
                || anyhow::bail!("renderer"),
                || {
                    finished.store(true, Ordering::SeqCst);
                    anyhow::bail!("decoder")
                },
            )
            .unwrap_err();
        assert_eq!(err.to_string(), "renderer");
        assert!(finished.load(Ordering::SeqCst));
    }

    #[test]
    fn failure_or_panic_prevents_publishing_the_decoder() {
        for panic in [false, true] {
            let err = SpeechLoad::default()
                .prepare::<()>(
                    DecoderMode::Preload,
                    || Ok(FileLoad::default()),
                    || {
                        assert!(!panic, "loader failure");
                        anyhow::bail!("decoder")
                    },
                )
                .unwrap_err();
            assert_eq!(
                err.to_string(),
                if panic {
                    "V2 decoder loader panicked"
                } else {
                    "decoder"
                }
            );
        }
    }
}
