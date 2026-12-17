//! Offline SikaDeer OCR, batch one. The vision and text networks share one
//! verified checkpoint. They use different positional embeddings and masks.
mod image;
mod layout;
mod page;
pub use page::{Block, Check, Field, Fields, Form, Line, Page, Region};
pub use text::Span;
mod ctc;
pub(crate) mod ops;
#[cfg(test)]
mod tests;
mod text;
mod vision;
mod weights;
use crate::{EOS, HIDDEN, MetalOptions, TOKENS, Timing};
use anyhow::{Result, ensure};
pub use image::{Geometry, Image};
use serde::Serialize;
use std::time::Instant;
use vision::{Network, Vision};
pub use weights::{REFERENCE, Snapshot};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Text,
    Line,
    Vertical,
    Markdown,
    Json,
    Kv,
}

impl Task {
    fn prompt(self) -> &'static str {
        match self {
            Self::Text | Self::Line | Self::Vertical => "<|ocr|>逐行辨識圖中文字。\n",
            Self::Markdown => "<|ocr|>將圖中文件轉成 Markdown。\n",
            Self::Json => "<|ocr|><|bbox|>依閱讀順序輸出各區塊的 JSON。\n",
            Self::Kv => "<|ocr|><|bbox|>擷取表單欄位，輸出 JSON。\n",
        }
    }
    fn budget(self, [h, w]: [usize; 2], chars: usize) -> usize {
        let n = (h.div_ceil(32) * w.div_ceil(32)) as f64;
        let mut cap = match self {
            Self::Text | Self::Line | Self::Vertical => 1.4 * n + 32.,
            Self::Markdown => 1.5 * n + 48.,
            Self::Json | Self::Kv => 1.5 * n + 128.,
        } as usize;
        if chars > 0 {
            cap = cap.min(5 * chars / 2 + 16);
        }
        cap.min(2048)
    }
}

pub struct Model {
    net: Box<dyn Network>,
    decoder: crate::Model,
    ctc: weights::Tables,
    alphabet: Vec<char>,
    pub fallback: Option<String>,
}

/// Additional wall-clock measurements for the single-image benchmark.
/// The model's regular output and its serialized metrics stay unchanged.
#[derive(Default, Serialize)]
pub struct ReadProfile {
    pub vision_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefix_tokens: usize,
}

#[derive(Serialize)]
pub struct Metrics {
    pub vision: Timing,
    pub decoder: Timing,
    pub ctc_ms: f64,
    pub wall_ms: f64,
    pub generated: usize,
    pub budget: usize,
    pub ctc_frames: usize,
}

#[derive(Serialize)]
pub struct Output {
    pub text: String,
    pub marked: String,
    pub decoder_text: String,
    pub ctc_text: Option<String>,
    pub uncertain: Vec<text::Span>,
    pub agreement: Option<f64>,
    pub stop: &'static str,
    pub fallback: Option<&'static str>,
    pub geometry: Geometry,
    pub metrics: Metrics,
    #[cfg(test)]
    #[serde(skip)]
    trace: tests::Trace,
}

impl Model {
    pub fn cpu(snapshot: Snapshot) -> Result<Self> {
        Self::cpu_with_vector_exp(snapshot, cfg!(target_os = "macos"))
    }

    /// Select the macOS vector exponential for vision attention. The scalar
    /// implementation remains available for numerical comparisons.
    pub fn cpu_with_vector_exp(snapshot: Snapshot, enabled: bool) -> Result<Self> {
        let (mut net, ctc) = Vision::new(crate::ops::cpu::Cpu, snapshot.vision)?;
        net.vector_exp = enabled && cfg!(target_os = "macos");
        Ok(Self {
            net: Box::new(net),
            decoder: crate::Model::cpu(snapshot.decoder)?,
            ctc,
            alphabet: snapshot.charset,
            fallback: None,
        })
    }
    pub fn metal(snapshot: Snapshot, auto: bool, options: MetalOptions) -> Result<Self> {
        #[cfg(target_os = "macos")]
        let failure = match crate::ops::metal::Metal::vision(options.tensor_ops) {
            Ok(engine) => {
                let decoder = crate::Model::metal(snapshot.decoder, auto, options)?;
                let fallback = decoder.fallback.clone();
                let (net, ctc): (Box<dyn Network>, _) = if fallback.is_some() {
                    let (net, ctc) = Vision::new(crate::ops::cpu::Cpu, snapshot.vision)?;
                    (Box::new(net), ctc)
                } else {
                    let (net, ctc) = Vision::new(engine, snapshot.vision)?;
                    (Box::new(net), ctc)
                };
                return Ok(Self {
                    net,
                    decoder,
                    ctc,
                    alphabet: snapshot.charset,
                    fallback,
                });
            }
            Err(e) => e,
        };
        #[cfg(not(target_os = "macos"))]
        let failure = anyhow::anyhow!("Metal requires macOS ({options:?})");
        if !auto {
            return Err(failure);
        }
        let mut model = Self::cpu(snapshot)?;
        model.fallback = Some(failure.to_string());
        Ok(model)
    }
    pub fn backend(&self) -> &str {
        &self.decoder.backend
    }
    /// A single visual prompt. Line and Vertical also run the CTC head.
    pub fn read(&self, image: &Image, task: Task, limit: usize) -> Result<Output> {
        self.read_inner(image, task, limit, None)
    }

    /// Time the visual encoder and projector, prompt prefill and token loop separately.
    pub fn read_profiled(
        &self,
        image: &Image,
        task: Task,
        limit: usize,
    ) -> Result<(Output, ReadProfile)> {
        let mut profile = ReadProfile::default();
        let output = self.read_inner(image, task, limit, Some(&mut profile))?;
        Ok((output, profile))
    }

    fn read_inner(
        &self,
        image: &Image,
        task: Task,
        limit: usize,
        mut profile: Option<&mut ReadProfile>,
    ) -> Result<Output> {
        ensure!(
            (1..=2048).contains(&limit),
            "OCR token limit must be in 1..=2048"
        );
        let start = Instant::now();
        let img = image.prepare()?;
        let vision = profile.as_ref().map(|_| Instant::now());
        #[cfg(target_os = "macos")]
        let f = objc2::rc::autoreleasepool(|_| self.net.encode(&img))?;
        #[cfg(not(target_os = "macos"))]
        let f = self.net.encode(&img)?;
        if let (Some(p), Some(t)) = (profile.as_deref_mut(), vision) {
            p.vision_ms = t.elapsed().as_secs_f64() * 1000.;
        }
        let begin = Instant::now();
        let ct = if matches!(task, Task::Line | Task::Vertical) {
            Some(ctc::read(
                &self.ctc,
                &self.alphabet,
                &f.grid,
                &img,
                task == Task::Vertical,
            )?)
        } else {
            None
        };
        let ctc_ms = begin.elapsed().as_secs_f64() * 1000.;
        let budget = limit.min(task.budget(
            img.size.fitted,
            ct.as_ref().map_or(0, |r| r.text.chars().count()),
        ));
        let a = &self.decoder.artifact;
        let prefix = [114689, 114658, 114684];
        let mut suffix = vec![114685];
        suffix.extend(a.encode(task.prompt())?);
        suffix.push(114659);
        let mut input = a.embeddings(&prefix)?;
        input.extend_from_slice(&f.visual);
        input.extend(a.embeddings(&suffix)?);
        let mut work = self
            .decoder
            .session(input.len() / HIDDEN + budget - 1, 256)?;
        let prefill = profile.as_ref().map(|_| Instant::now());
        let mut logits = work.push_embeddings(&input)?;
        if let (Some(p), Some(t)) = (profile.as_deref_mut(), prefill) {
            p.prefix_tokens = input.len() / HIDDEN;
            p.prefill_ms = t.elapsed().as_secs_f64() * 1000.;
        }
        let decode = profile.as_ref().map(|_| Instant::now());
        #[cfg(test)]
        let first = logits.clone();
        let mut ids = vec![];
        let mut stop = "cap";
        for _ in 0..budget {
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            ensure!(best < TOKENS, "OCR decoder selected a padded ID");
            let id = best as u32;
            if id == EOS {
                stop = "eos";
                break;
            }
            ids.push(id);
            if ids.len() % 8 == 0 && text::trim_loop(&mut ids) {
                stop = "loop";
                break;
            }
            if ids.len() == budget {
                break;
            }
            logits = work.push(&[id])?;
        }
        work.finish()?;
        if let (Some(p), Some(t)) = (profile, decode) {
            p.decode_ms = t.elapsed().as_secs_f64() * 1000.;
        }
        let decoder_text = a.decode(&ids, true)?;
        let check = text::review(&decoder_text, ct.as_ref(), stop);
        let metrics = Metrics {
            vision: f.timing,
            decoder: work.timing(),
            ctc_ms,
            wall_ms: start.elapsed().as_secs_f64() * 1000.,
            generated: ids.len(),
            budget,
            ctc_frames: ct.as_ref().map_or(0, |r| r.frames),
        };
        Ok(Output {
            text: check.text,
            marked: check.marked,
            uncertain: check.spans,
            agreement: check.agreement,
            fallback: check.fallback,
            decoder_text,
            ctc_text: ct.as_ref().map(|r| r.text.clone()),
            stop,
            metrics,
            geometry: img.size,
            #[cfg(test)]
            trace: tests::Trace {
                f,
                ct,
                ids,
                first,
                suffix,
            },
        })
    }
}
