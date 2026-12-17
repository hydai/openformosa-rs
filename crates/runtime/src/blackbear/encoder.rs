use super::{
    CAPACITY,
    condition::{self, Tables},
    weights::Acoustic,
};
use crate::{
    Timing,
    flash::{CHUNK, Frame, Frontend, stack::Stage},
    ops::{Encoder, Engine, Storage},
};
use anyhow::{Result, ensure};
use std::collections::HashMap;

pub(super) trait Network {
    fn start(&self, prompt: &[f32], incremental: bool) -> Result<Box<dyn Forward + '_>>;
}
pub(super) trait Forward {
    fn encode(&mut self, input: &mut States) -> Result<Timing>;
}

pub(super) struct Graph<E: Engine> {
    engine: E,
    weights: HashMap<String, E::Buffer>,
}

impl<E: Engine> Graph<E> {
    pub(super) fn new(engine: E, weights: &Acoustic) -> Result<(Self, Tables)> {
        let mut device = HashMap::new();
        let mut host = Tables::new();
        for (key, v) in weights.tensors() {
            ensure!(v.iter().all(|x| x.is_finite()), "non-finite {key}");
            if key.starts_with("conditioner.") || key.starts_with("bridge.") {
                host.insert(key.into(), v);
            } else if let Some(name) = key.strip_prefix("encoder.")
                && (name.starts_with("input_conv.")
                    || name.starts_with("down.")
                    || name.starts_with("stages."))
                && !name.contains(".text_residual.")
            {
                device.insert(name.into(), engine.upload(v)?);
            }
        }
        Ok((
            Self {
                engine,
                weights: device,
            },
            host,
        ))
    }
}

struct Work<'a, E: Engine> {
    graph: &'a Graph<E>,
    stages: Vec<Stage<E::Buffer>>,
}

impl<E: Engine> Network for Graph<E> {
    fn start(&self, prompt: &[f32], incremental: bool) -> Result<Box<dyn Forward + '_>> {
        let n = prompt.len() / 384;
        ensure!(
            (1..=512).contains(&n) && prompt.len() == n * 384,
            "bad acoustic condition"
        );
        let mut x = prompt.to_vec();
        x.resize(n.next_multiple_of(16) * 384, 0.);
        let input = self.engine.upload(x)?;
        let mut stages = vec![];
        for i in 0..3 {
            let rows = CAPACITY.div_ceil(320 << i);
            stages.push(Stage::new(
                &self.engine,
                &self.weights,
                &input,
                n,
                i,
                rows,
                incremental,
            )?);
        }
        Ok(Box::new(Work {
            graph: self,
            stages,
        }))
    }
}

#[derive(Default)]
pub(super) struct States {
    pub frames: Vec<Frame>,
    pub mel: Vec<f32>,
    pub layers: [Vec<f32>; 3],
    pub audio: Vec<f32>,
    consumed: usize,
}

impl States {
    // Every 640 ms boundary is aligned to 64 Mel hops and all three strides.
    // Retaining the previous chunk covers the sinc taps and the 600-sample
    // analysis window. EOF-only rows must never leak into a partial.
    fn append(&mut self, frontend: &Frontend, pcm: &[i16], eof: bool) -> Result<()> {
        ensure!(
            pcm.len() <= CAPACITY
                && pcm.len() >= self.consumed
                && (eof || pcm.len() == self.consumed + CHUNK),
            "invalid BlackBear packet"
        );
        if pcm.is_empty() {
            return Ok(());
        }
        let base = self.consumed.saturating_sub(CHUNK);
        let part = frontend.extract_window(&pcm[base..])?;
        let skip = self
            .frames
            .len()
            .checked_sub(base / 160)
            .ok_or_else(|| anyhow::anyhow!("invalid frame offset"))?;
        let end = if eof {
            part.frames.len()
        } else {
            part.frames
                .partition_point(|f| f.chunk <= (pcm.len() - base) / CHUNK)
        };
        ensure!(skip <= end, "missing acoustic history");
        self.mel.extend_from_slice(&part.mel[skip * 128..end * 128]);
        self.frames
            .extend(part.frames[skip..end].iter().map(|f| Frame {
                end: f.end + base / 2 * 3,
                chunk: f.chunk + base / CHUNK,
            }));
        self.consumed = pcm.len();
        Ok(())
    }
    pub(super) fn update(
        &mut self,
        work: &mut dyn Forward,
        frontend: &Frontend,
        w: &Tables,
        pcm: &[i16],
        eof: bool,
    ) -> Result<Timing> {
        self.append(frontend, pcm, eof)?;
        let first = self.layers[2].len();
        let timing = work.encode(self)?;
        self.audio
            .extend(condition::bridge(w, &self.layers[2][first..])?);
        Ok(timing)
    }
}

impl<E: Engine> Forward for Work<'_, E> {
    fn encode(&mut self, input: &mut States) -> Result<Timing> {
        let mut t = Timing::default();
        for (i, stage) in self.stages.iter_mut().enumerate() {
            let frames = input
                .frames
                .iter()
                .step_by(2 << i)
                .copied()
                .collect::<Vec<_>>();
            let past = input.layers[i].len() / 640;
            if past == frames.len() {
                continue;
            }
            let source = if i == 0 {
                &input.mel
            } else {
                &input.layers[i - 1]
            };
            let cmd = self.graph.engine.begin()?;
            let result = stage.run(&cmd, &self.graph.weights, source, &frames, past)?;
            let time = cmd.finish()?;
            t.encode_ms += time.encode_ms;
            t.gpu_ms += time.gpu_ms;
            t.wait_ms += time.wait_ms;
            t.tensor_dispatches += time.tensor_dispatches;
            let values = result.read(0..(frames.len() - past) * 640);
            ensure!(values.iter().all(|v| v.is_finite()), "nonfinite stage {i}");
            input.layers[i].extend(values);
        }
        Ok(t)
    }
}

#[test]
fn frontend_grid_and_eof() -> Result<()> {
    let front = Frontend::default();
    let signal = (0..CAPACITY)
        .map(|i| ((i * 1129) % 65536) as i16)
        .collect::<Vec<_>>();
    for n in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 4 * CHUNK + 413, CAPACITY] {
        let pcm = &signal[..n];
        let mut frames = States::default();
        for i in 1..=pcm.len() / CHUNK {
            frames.append(&front, &pcm[..i * CHUNK], false)?;
        }
        frames.append(&front, pcm, true)?;
        let expected = front.extract_window(pcm)?;
        assert_eq!(frames.frames, expected.frames);
        assert_eq!(frames.mel.len(), expected.mel.len());
        assert!(
            frames
                .mel
                .iter()
                .zip(expected.mel)
                .all(|(x, y)| (x - y).abs() < 1e-3)
        );
    }
    Ok(())
}
