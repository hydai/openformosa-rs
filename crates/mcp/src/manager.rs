//! A single admission loop owns all cache metadata. A worker creates, uses
//! and drops one model on its own OS thread; only owned requests cross threads.
use crate::{
    BatchMode, Options, batching,
    catalog::{Catalog, Id, Request},
    engine::{self, Model, Payload},
    failure,
};
use anyhow::{Context, Result, ensure};
use rmcp::model::CallToolResult;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs::File,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

const QUEUE: usize = 4;

// Per-model reservations in MiB. See the single-model RSS samples and their
// limitations in docs/records/2026-12-18-shared-inference.md. Include room for
// expanded matrices, decoder workspaces and temporary activations.
fn reservation(id: Id) -> u64 {
    match id {
        Id::Flash => 768,
        Id::Blackbear => 11264,
        Id::Barbet | Id::V1 => 9216,
        Id::V2 => 10240,
        #[cfg(feature = "ocr")]
        Id::Sikadeer => 9216,
    }
}

#[cfg(target_os = "macos")]
#[allow(
    deprecated,
    reason = "use libc's Mach port accessors with its host_statistics64 bindings"
)]
fn reusable_pages() -> Option<u64> {
    unsafe extern "C" {
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            name: libc::mach_port_t,
        ) -> libc::kern_return_t;
    }
    let mut vm = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut len = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: the output buffer is sized in Mach words. Older kernels may
    // return a shorter version. All fields are integers and the unused tail
    // is zeroed. Only the prefix through inactive_count is needed.
    unsafe {
        let host = libc::mach_host_self();
        let code =
            libc::host_statistics64(host, libc::HOST_VM_INFO64, vm.as_mut_ptr().cast(), &mut len);
        mach_port_deallocate(libc::mach_task_self(), host);
        let bytes = len as usize * size_of::<libc::integer_t>();
        if code != 0 || bytes < std::mem::offset_of!(libc::vm_statistics64, wire_count) {
            return None;
        }
        let vm = vm.assume_init();
        Some(u64::from(vm.free_count) + u64::from(vm.inactive_count))
    }
}

fn automatic_budget() -> Result<u64> {
    // SAFETY: sysconf accepts these integer keys without additional arguments.
    let (pages, size) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    ensure!(
        pages > 0 && size > 0,
        "Cannot estimate memory. Supply --budget-mib."
    );
    let physical = ((pages as u64) * (size as u64)) >> 20;
    #[cfg(target_os = "macos")]
    let available = reusable_pages()
        .map(|p| (p * (size as u64)) >> 20)
        .unwrap_or(physical / 2);
    #[cfg(not(target_os = "macos"))]
    let available = physical / 2;
    Ok((physical * 3 / 5).min(available * 3 / 4))
}

pub struct Limits {
    count: usize,
    budget: u64,
    parallelism: usize,
    idle: Duration,
}

impl Limits {
    pub fn new(opts: &Options, catalog: &Catalog) -> Result<Self> {
        let count =
            usize::from(
                opts.max_resident
                    .unwrap_or(if opts.listen.is_some() { 6 } else { 1 }),
            );
        let budget = match opts.budget_mib {
            Some(mib) => mib,
            None if opts.listen.is_none() && count == 1 => u64::MAX,
            None => automatic_budget()?,
        };
        ensure!(
            opts.preload.len() <= count,
            "Preload exceeds --max-resident"
        );
        for (i, id) in opts.preload.iter().enumerate() {
            ensure!(
                catalog.models.contains(id) && !opts.preload[..i].contains(id),
                "Unknown, disabled or duplicate preload: {id:?}"
            );
        }
        ensure!(
            opts.preload.iter().copied().map(reservation).sum::<u64>() <= budget,
            "Preload exceeds the {budget} MiB model budget"
        );
        Ok(Self {
            count,
            budget,
            parallelism: opts.parallelism.into(),
            idle: Duration::from_secs(opts.idle_seconds),
        })
    }
}

type Reply = oneshot::Sender<CallToolResult>;

enum Event {
    Submit(Request, Reply, OwnedSemaphorePermit),
    Finished(Id),
    Stop,
}

#[derive(Clone)]
pub struct Dispatcher {
    events: Sender<Event>,
    permits: Arc<Semaphore>,
    snapshot: Arc<Mutex<Value>>,
    packed_steps: Arc<AtomicU64>,
}

impl Dispatcher {
    pub fn status(&self) -> Value {
        let mut status = self.snapshot.lock().unwrap().clone();
        status["packed_steps"] = json!(self.packed_steps.load(Ordering::Relaxed));
        status
    }

    pub fn submit(
        &self,
        request: Request,
    ) -> std::result::Result<oneshot::Receiver<CallToolResult>, &'static str> {
        let permit = self
            .permits
            .clone()
            .try_acquire_owned()
            .map_err(|_| "Queue full. Retry later.")?;
        let (send, recv) = oneshot::channel();
        self.events
            .send(Event::Submit(request, send, permit))
            .map_err(|_| "Manager unavailable. Restart the server.")?;
        Ok(recv)
    }

    pub fn shutdown(self) {
        let _ = self.events.send(Event::Stop);
    }
}

// A task stays pinned through cancellation, errors and reply delivery. Only
// the manager receives completions, so a queued request cannot race eviction.
struct Completion(Id, Sender<Event>);
impl Drop for Completion {
    fn drop(&mut self) {
        let _ = self.1.send(Event::Finished(self.0));
    }
}

pub struct Task {
    pub data: Payload,
    pub reply: Reply,
    pub cached: bool,
    pub waiting: Option<OwnedSemaphorePermit>,
    _done: Completion,
}

pub fn diagnostic(error: anyhow::Error) -> CallToolResult {
    eprintln!("OpenFormosa: {error:#}");
    failure(
        error
            .downcast_ref::<engine::PublicError>()
            .map(ToString::to_string)
            .unwrap_or_else(|| "Inference failed. Check the server diagnostics.".into()),
    )
}

struct Worker {
    id: Id,
    tasks: Sender<Task>,
    handle: JoinHandle<()>,
    outstanding: usize,
    last: Instant,
}

impl Worker {
    fn load(id: Id, opts: Arc<Options>, packed_steps: Arc<AtomicU64>) -> Result<Self> {
        let (tasks, incoming) = mpsc::channel::<Task>();
        let (ready, started) = mpsc::sync_channel(1);
        let handle = thread::Builder::new()
            .name(format!("inference-{id:?}"))
            .spawn(move || {
                let mut model = match Model::load(id, &opts) {
                    Ok(model) => model,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                let (backend, fallback) = model.backend();
                if let Some(reason) = fallback {
                    eprintln!("{id:?} fallback: {reason}");
                }
                eprintln!("Loaded {id:?} on {backend}");
                if ready.send(Ok(())).is_err() {
                    return;
                }
                if let Model::Barbet(text) = &model
                    && opts.batch_mode != BatchMode::Serial
                {
                    batching::serve(text, &opts, incoming, &packed_steps);
                    return;
                }
                for mut task in incoming {
                    task.waiting.take();
                    if task.reply.is_closed() {
                        continue;
                    }
                    let output = model
                        .run(id, task.data, task.cached, || task.reply.is_closed())
                        .unwrap_or_else(diagnostic);
                    let _ = task.reply.send(output);
                }
            })?;
        started
            .recv()
            .context("Model worker stopped during initialization")??;
        Ok(Self {
            id,
            tasks,
            handle,
            outstanding: 0,
            last: Instant::now(),
        })
    }

    fn stop(self) {
        drop(self.tasks);
        if self.handle.join().is_err() {
            eprintln!("Model worker panicked: {:?}", self.id);
        }
    }
}

struct Pending(Id, Payload, Reply, OwnedSemaphorePermit);
struct Manager {
    opts: Arc<Options>,
    limits: Limits,
    directory: Option<File>,
    workers: Vec<Worker>,
    pending: VecDeque<Pending>,
    loads: u64,
    dispatcher: Dispatcher,
}

impl Manager {
    fn reserved(&self) -> u64 {
        self.workers.iter().map(|w| reservation(w.id)).sum()
    }
    fn update(&self) {
        let resident: Vec<_> = self.workers.iter().map(|w| w.id).collect();
        let in_flight: usize = self.workers.iter().map(|w| w.outstanding).sum();
        let cache = json!({
            "resident":resident, "loads":self.loads,
            "in_flight":in_flight, "pending":self.pending.len(),
            "reserved_mib":self.reserved(),
            "budget_mib":(self.limits.budget!=u64::MAX).then_some(self.limits.budget),
            "max_resident":self.limits.count, "parallelism":self.limits.parallelism,
        });
        *self.dispatcher.snapshot.lock().unwrap() = cache;
    }

    fn retire(&mut self, index: usize) {
        let worker = self.workers.swap_remove(index);
        debug_assert_eq!(worker.outstanding, 0);
        eprintln!("Unloading {:?}", worker.id);
        worker.stop();
        self.update();
    }

    fn expire(&mut self) {
        for i in (0..self.workers.len()).rev() {
            let w = &self.workers[i];
            if w.outstanding == 0
                && (w.last.elapsed() >= self.limits.idle || w.handle.is_finished())
            {
                self.retire(i);
            }
        }
    }

    fn can_run(&self, id: Id) -> bool {
        let mut active = 0;
        let mut busy_memory = 0;
        for w in &self.workers {
            if w.outstanding == 0 {
                continue;
            }
            if w.id == id {
                return true;
            }
            active += 1;
            busy_memory += reservation(w.id);
        }
        active < self.limits.parallelism
            && active < self.limits.count
            && busy_memory + reservation(id) <= self.limits.budget
    }

    fn load(&mut self, id: Id) -> Result<usize> {
        while self.workers.len() >= self.limits.count
            || self.reserved() + reservation(id) > self.limits.budget
        {
            let (idx, _) = self
                .workers
                .iter()
                .enumerate()
                .filter(|(_, w)| w.outstanding == 0)
                .min_by_key(|(_, w)| w.last)
                .context("No idle model for eviction")?;
            self.retire(idx);
        }
        self.workers.push(Worker::load(
            id,
            self.opts.clone(),
            self.dispatcher.packed_steps.clone(),
        )?);
        self.loads += 1;
        self.update();
        Ok(self.workers.len() - 1)
    }

    fn schedule(&mut self) {
        self.pending.retain(|p| !p.2.is_closed());
        // A stream of new requests for an already busy model must not starve
        // a different model waiting for space in the cache.
        while self.pending.front().is_some_and(|p| self.can_run(p.0)) {
            let Pending(id, data, reply, permit) = self.pending.pop_front().unwrap();
            let hit = self.workers.iter().position(|w| w.id == id);
            let index = match hit {
                Some(i) => i,
                None => match self.load(id) {
                    Ok(i) => i,
                    Err(e) => {
                        eprintln!("Cannot load {id:?}: {e:#}");
                        let _ = reply.send(failure(
                            "Model verification or initialization failed. Check local assets and device.",
                        ));
                        continue;
                    }
                },
            };
            let worker = &mut self.workers[index];
            worker.outstanding += 1;
            let task = Task {
                data,
                reply,
                cached: hit.is_some(),
                waiting: Some(permit),
                _done: Completion(id, self.dispatcher.events.clone()),
            };
            if let Err(e) = worker.tasks.send(task) {
                let _ =
                    e.0.reply
                        .send(failure("Worker stopped. Retry the request."));
            }
        }
    }

    fn run(mut self, events: Receiver<Event>) {
        loop {
            self.expire();
            self.schedule();
            self.update();
            let wait = self
                .workers
                .iter()
                .filter(|w| w.outstanding == 0)
                .map(|w| self.limits.idle.saturating_sub(w.last.elapsed()))
                .min()
                .unwrap_or(self.limits.idle);
            match events.recv_timeout(wait) {
                Ok(Event::Submit(request, reply, permit)) => {
                    if reply.is_closed() {
                        continue;
                    }
                    let id = request.model;
                    if reservation(id) > self.limits.budget {
                        let _ = reply.send(failure("Model exceeds the configured memory budget."));
                        continue;
                    }
                    match engine::prepare(request, self.directory.as_ref()) {
                        Ok(data) => self.pending.push_back(Pending(id, data, reply, permit)),
                        Err(e) => {
                            let _ = reply.send(diagnostic(e));
                        }
                    }
                }
                Ok(Event::Finished(id)) => {
                    if let Some(worker) = self.workers.iter_mut().find(|w| w.id == id) {
                        worker.outstanding -= 1;
                        worker.last = Instant::now();
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Ok(Event::Stop) | Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        for w in self.workers {
            w.stop();
        }
    }
}

pub fn start(
    opts: Options,
    directory: Option<File>,
    limits: Limits,
) -> Result<(Dispatcher, JoinHandle<()>)> {
    let (events, rx) = mpsc::channel();
    let dispatcher = Dispatcher {
        events,
        permits: Arc::new(Semaphore::new(QUEUE)),
        snapshot: Arc::new(Mutex::new(Value::Null)),
        packed_steps: Arc::new(AtomicU64::new(0)),
    };
    let mut manager = Manager {
        opts: Arc::new(opts),
        limits,
        directory,
        workers: Vec::new(),
        pending: VecDeque::new(),
        loads: 0,
        dispatcher: dispatcher.clone(),
    };
    for id in manager.opts.preload.clone() {
        manager.load(id)?;
    }
    // A later cold load may take longer than the entire idle timeout. Give
    // every preload its full first idle period once clients can reach it.
    let ready = Instant::now();
    for worker in &mut manager.workers {
        worker.last = ready;
    }
    manager.update();
    let handle = thread::Builder::new()
        .name("model-manager".into())
        .spawn(move || manager.run(rx))?;
    Ok((dispatcher, handle))
}
