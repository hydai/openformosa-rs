//! One Barbet worker owns the weights. Each decode slot belongs to one
//! request until EOS, cancellation or its token limit. Prefill is independent.
use crate::{
    BatchMode, Options,
    catalog::Id,
    engine::{Payload, response},
    manager::{Task, diagnostic},
};
use anyhow::Result;
use openformosa_rs_runtime::{self as rt, DecodeBatch};
use serde_json::json;
use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::Receiver,
    },
    time::{Duration, Instant},
};

struct Sequence {
    task: Task,
    tokens: Vec<u32>,
    limit: usize,
    peak: usize,
    packed: usize,
    refilled: bool,
}

impl Sequence {
    fn finish(self, model: &rt::Model) {
        let result = model
            .artifact
            .decode(&self.tokens, true)
            .map(|text| {
                response(
                    json!({
                        "text":text, "batch_peak":self.peak,
                        "batched_steps":self.packed, "refilled":self.refilled,
                    }),
                    Id::Barbet,
                    &model.backend,
                    self.task.cached,
                )
            })
            .unwrap_or_else(diagnostic);
        let _ = self.task.reply.send(result);
    }
}

struct Group<'m> {
    packed_steps: &'m AtomicU64,
    model: &'m rt::Model,
    batch: Box<dyn DecodeBatch + 'm>,
    slots: Vec<Option<Sequence>>,
}

impl Group<'_> {
    fn emit(&mut self, i: usize, token: u32, width: usize) {
        let seq = self.slots[i].as_mut().unwrap();
        seq.peak = seq.peak.max(width);
        seq.packed += usize::from(width > 1);
        if token != rt::EOS {
            seq.tokens.push(token);
        }
        if token == rt::EOS || seq.tokens.len() >= seq.limit {
            self.batch.remove(i);
            self.slots[i].take().unwrap().finish(self.model);
        }
    }

    fn admit(&mut self, i: usize, mut task: Task, refilled: bool) {
        task.waiting.take();
        if task.reply.is_closed() {
            return;
        }
        let Payload::Prompt(prompt, limit) = &task.data else {
            unreachable!()
        };
        let limit = *limit;
        let start = self
            .model
            .artifact
            .prompt(prompt, false)
            .and_then(|ids| self.batch.start(i, &ids, limit));
        match start {
            Err(e) => {
                let _ = task.reply.send(diagnostic(e));
            }
            Ok(token) => {
                self.slots[i] = Some(Sequence {
                    task,
                    tokens: vec![],
                    limit,
                    peak: 1,
                    packed: 0,
                    refilled,
                });
                self.emit(i, token, 1);
            }
        }
    }

    fn decode(&mut self, incoming: &Receiver<Task>, continuous: bool) -> Result<()> {
        loop {
            for (i, slot) in self.slots.iter_mut().enumerate() {
                if slot.as_ref().is_some_and(|s| s.task.reply.is_closed()) {
                    self.batch.remove(i);
                    *slot = None;
                }
            }
            if self.slots.iter().all(Option::is_none) {
                return Ok(());
            }
            if continuous {
                // At most one admission per vacancy per token. Short prompts
                // cannot keep the existing sequences waiting indefinitely.
                for i in 0..self.slots.len() {
                    if self.slots[i].is_none() {
                        let Ok(task) = incoming.try_recv() else { break };
                        self.admit(i, task, true);
                    }
                }
            }
            let active: Vec<_> = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().map(|_| i))
                .collect();
            let tokens = self.batch.advance(&active)?;
            if active.len() > 1 {
                self.packed_steps.fetch_add(1, Ordering::Relaxed);
            }
            for (&i, token) in active.iter().zip(tokens) {
                self.emit(i, token, active.len());
            }
        }
    }
}

pub fn serve(
    model: &rt::Model,
    opts: &Options,
    incoming: Receiver<Task>,
    packed_steps: &AtomicU64,
) {
    let width = usize::from(opts.batch_size);
    while let Ok(mut first) = incoming.recv() {
        first.waiting.take();
        if first.reply.is_closed() {
            continue;
        }
        let deadline = Instant::now() + Duration::from_millis(opts.batch_wait_ms);
        let mut tasks = vec![first];
        while tasks.len() < width {
            let Ok(mut task) =
                incoming.recv_timeout(deadline.saturating_duration_since(Instant::now()))
            else {
                break;
            };
            task.waiting.take();
            if !task.reply.is_closed() {
                tasks.push(task);
            }
        }
        let batch = match model.decode_batch(width) {
            Ok(batch) => batch,
            Err(e) => {
                let _ = tasks.pop().unwrap().reply.send(diagnostic(e));
                for t in tasks {
                    let _ = t.reply.send(crate::failure("Unable to allocate batch."));
                }
                continue;
            }
        };
        let mut group = Group {
            packed_steps,
            model,
            batch,
            slots: (0..width).map(|_| None).collect(),
        };
        for (i, task) in tasks.into_iter().enumerate() {
            group.admit(i, task, false);
        }
        if let Err(error) = group.decode(&incoming, opts.batch_mode == BatchMode::Continuous) {
            eprintln!("Barbet decode: {error:#}");
            for seq in group.slots.into_iter().flatten() {
                let _ = seq.task.reply.send(crate::failure(
                    "Batch decode failed. Check server diagnostics.",
                ));
            }
        }
    }
}
