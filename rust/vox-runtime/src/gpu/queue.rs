//! The GPU lane's waiting jobs, the order they run in, and the dispatcher
//! that runs them.

use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
};

use tokio::{runtime::Handle, sync::Notify};

use super::{Class, Engine, GpuError, QueueLoad};

const INTERACTIVE_BURST: usize = 3;
const MAX_PENDING: usize = 96;

/// The lane shared by every [`super::Gpu`] clone; dropping it closes the
/// queue.
pub(super) struct Owner {
    pub(super) queue: Arc<Queue>,
    pub(super) handle: Handle,
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.queue.close();
    }
}

/// The waiting jobs, in the order [`State`] picks them.
#[derive(Default)]
pub(super) struct Queue {
    state: Mutex<State>,
    ready: Notify,
}

impl Queue {
    /// Adds `job` to the waiting jobs. The returned guard withdraws it if
    /// dropped before the job starts.
    pub(super) fn push(&self, job: Job) -> Result<Pending<'_>, GpuError> {
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Err(GpuError::Closed);
        }
        if state.waiting.len() == MAX_PENDING {
            return Err(GpuError::Busy);
        }
        let identity = Arc::clone(&job.ticket);
        state.waiting.push_back(job);
        self.ready.notify_one();
        Ok(Pending {
            queue: self,
            identity,
        })
    }

    pub(super) fn load(&self, engine: Engine) -> QueueLoad {
        let state = self.state.lock().unwrap();
        let mut load = QueueLoad {
            available: !state.closed,
            ..QueueLoad::default()
        };
        for job in state.waiting.iter().filter(|job| job.engine == engine) {
            load.pending_jobs += 1;
            load.pending_units += job.units;
        }
        if let Some((running, units)) = state.running {
            if running == engine {
                load.running_units = units;
            }
        }
        load
    }

    fn close(&self) {
        let waiting = {
            let mut state = self.state.lock().unwrap();
            state.closed = true;
            std::mem::take(&mut state.waiting)
        };
        self.ready.notify_one();
        drop(waiting);
    }

    async fn next(&self) -> Option<Job> {
        loop {
            {
                let mut state = self.state.lock().unwrap();
                if state.closed {
                    return None;
                }
                if let Some(job) = state.pop() {
                    state.running = Some((job.engine, job.units));
                    return Some(job);
                }
            }
            self.ready.notified().await;
        }
    }
}

#[derive(Default)]
struct State {
    waiting: VecDeque<Job>,
    running: Option<(Engine, usize)>,
    interactive_burst: usize,
    last_interactive: Option<Class>,
    closed: bool,
}

impl State {
    fn pop(&mut self) -> Option<Job> {
        let first = |class| self.waiting.iter().position(|job| job.class == class);
        let live = first(Class::LiveFinal);
        let opening = first(Class::ReplyOpening);
        let background = first(Class::Background);
        let preferred = if self.last_interactive == Some(Class::LiveFinal) {
            opening.or(live)
        } else {
            live.or(opening)
        };
        let index = if self.interactive_burst >= INTERACTIVE_BURST {
            background.or(preferred)
        } else {
            preferred.or(background)
        }?;
        let job = self.waiting.remove(index)?;
        if job.class == Class::Background {
            self.interactive_burst = 0;
        } else {
            self.interactive_burst = (self.interactive_burst + 1).min(INTERACTIVE_BURST);
            self.last_interactive = Some(job.class);
        }
        Some(job)
    }
}

/// One queued unit of GPU work. `ticket` identifies it for withdrawal.
pub(super) struct Job {
    pub(super) ticket: Arc<()>,
    pub(super) engine: Engine,
    pub(super) class: Class,
    pub(super) units: usize,
    pub(super) work: Pin<Box<dyn Future<Output = ()> + Send>>,
}

/// Withdraws its job from the queue when dropped, unless it already started.
pub(super) struct Pending<'a> {
    queue: &'a Queue,
    identity: Arc<()>,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        let removed = {
            let mut state = self.queue.state.lock().unwrap();
            state
                .waiting
                .iter()
                .position(|job| Arc::ptr_eq(&job.ticket, &self.identity))
                .and_then(|index| state.waiting.remove(index))
        };
        drop(removed);
    }
}

struct Dispatcher(Arc<Queue>);

impl Drop for Dispatcher {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().running = None;
        self.0.close();
    }
}

/// Runs queued jobs one at a time until the queue closes, closing it if the
/// dispatcher itself stops.
pub(super) async fn dispatch(queue: Arc<Queue>) {
    let dispatcher = Dispatcher(queue);
    while let Some(job) = dispatcher.0.next().await {
        let _ = tokio::spawn(job.work).await;
        dispatcher.0.state.lock().unwrap().running = None;
    }
}
