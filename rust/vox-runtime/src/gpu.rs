use std::{
    collections::VecDeque,
    fmt,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
};

use tokio::{
    runtime::{Builder, Handle},
    sync::{oneshot, Notify},
};

const INTERACTIVE_BURST: usize = 3;
const MAX_PENDING: usize = 96;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Engine {
    Recognition,
    Synthesis,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    LiveFinal,
    ReplyOpening,
    Background,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuError {
    Busy,
    Closed,
}

pub struct Outcome<T> {
    value: T,
    after_reply: Option<Box<dyn FnOnce() + Send>>,
}

impl<T> Outcome<T> {
    pub fn success(value: T) -> Self {
        Self {
            value,
            after_reply: None,
        }
    }

    pub fn then(value: T, after_reply: impl FnOnce() + Send + 'static) -> Self {
        Self {
            value,
            after_reply: Some(Box::new(after_reply)),
        }
    }
}

impl fmt::Display for GpuError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => formatter.write_str("GPU queue is full"),
            Self::Closed => formatter.write_str("GPU scheduler is closed"),
        }
    }
}

impl std::error::Error for GpuError {}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct QueueLoad {
    pub pending_jobs: usize,
    pub pending_units: usize,
    pub running_units: usize,
    pub available: bool,
}

#[derive(Clone)]
pub struct Gpu(Arc<Owner>);

impl Gpu {
    pub fn start() -> std::io::Result<Self> {
        let runtime = Builder::new_current_thread().enable_all().build()?;
        let handle = runtime.handle().clone();
        let queue = Arc::new(Queue::default());
        let dispatcher = Arc::clone(&queue);
        std::thread::Builder::new()
            .name("vox-gpu".into())
            .spawn(move || runtime.block_on(dispatch(dispatcher)))?;
        Ok(Self(Arc::new(Owner { queue, handle })))
    }

    pub fn prepare<T, F>(&self, engine: Engine, initialize: F) -> Result<T, GpuError>
    where
        T: Send + 'static,
        F: Future<Output = T> + Send + 'static,
    {
        let (ready, result) = std::sync::mpsc::sync_channel(1);
        let gpu = self.clone();
        self.0.handle.spawn(async move {
            let _ = ready.send(gpu.run(engine, Class::Background, 0, initialize).await);
        });
        result.recv().map_err(|_| GpuError::Closed)?
    }

    pub async fn run<T, F>(
        &self,
        engine: Engine,
        class: Class,
        units: usize,
        work: F,
    ) -> Result<T, GpuError>
    where
        T: Send + 'static,
        F: Future<Output = T> + Send + 'static,
    {
        self.run_with_outcome(
            engine,
            class,
            units,
            async move { Outcome::success(work.await) },
        )
        .await
    }

    pub async fn run_with_outcome<T, F>(
        &self,
        engine: Engine,
        class: Class,
        units: usize,
        work: F,
    ) -> Result<T, GpuError>
    where
        T: Send + 'static,
        F: Future<Output = Outcome<T>> + Send + 'static,
    {
        let (reply, result) = oneshot::channel();
        let identity = Arc::new(());
        let job = Job {
            ticket: Arc::clone(&identity),
            engine,
            class,
            units,
            work: Box::pin(async move {
                if !reply.is_closed() {
                    let outcome = work.await;
                    let _ = reply.send(outcome.value);
                    if let Some(after_reply) = outcome.after_reply {
                        after_reply();
                    }
                }
            }),
        };
        let queue = &self.0.queue;
        queue.push(job)?;
        let _pending = Pending { queue, identity };
        result.await.map_err(|_| GpuError::Closed)
    }

    pub fn load(&self, engine: Engine) -> QueueLoad {
        let state = self.0.queue.state.lock().unwrap();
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
}

struct Owner {
    queue: Arc<Queue>,
    handle: Handle,
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.queue.close();
    }
}

#[derive(Default)]
struct Queue {
    state: Mutex<State>,
    ready: Notify,
}

impl Queue {
    fn push(&self, job: Job) -> Result<(), GpuError> {
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Err(GpuError::Closed);
        }
        if state.waiting.len() == MAX_PENDING {
            return Err(GpuError::Busy);
        }
        state.waiting.push_back(job);
        self.ready.notify_one();
        Ok(())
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

struct Job {
    ticket: Arc<()>,
    engine: Engine,
    class: Class,
    units: usize,
    work: Pin<Box<dyn Future<Output = ()> + Send>>,
}

struct Pending<'a> {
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

async fn dispatch(queue: Arc<Queue>) {
    let dispatcher = Dispatcher(queue);
    while let Some(job) = dispatcher.0.next().await {
        let _ = tokio::spawn(job.work).await;
        dispatcher.0.state.lock().unwrap().running = None;
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;
    use tokio::{
        sync::{mpsc, oneshot},
        time::{sleep, timeout},
    };

    use super::*;

    async fn wait_until(mut predicate: impl FnMut() -> bool) {
        timeout(Duration::from_secs(3), async {
            while !predicate() {
                sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn shared_lane_prioritizes_live_and_opening_audio_but_serves_waiting_articles() {
        let gpu = Gpu::start().unwrap();
        let (entered, running) = oneshot::channel();
        let (release, blocker) = oneshot::channel();
        let gate = gpu.clone();
        let active = tokio::spawn(async move {
            gate.run(Engine::Recognition, Class::Background, 1, async move {
                entered.send(()).unwrap();
                blocker.await.unwrap();
            })
            .await
            .unwrap();
        });
        timeout(Duration::from_secs(3), running)
            .await
            .unwrap()
            .unwrap();
        let (report, mut reports) = mpsc::unbounded_channel();
        let mut jobs = Vec::new();
        for (index, (engine, class)) in [
            (Engine::Synthesis, Class::Background),
            (Engine::Synthesis, Class::ReplyOpening),
            (Engine::Recognition, Class::LiveFinal),
            (Engine::Synthesis, Class::ReplyOpening),
            (Engine::Recognition, Class::LiveFinal),
        ]
        .into_iter()
        .enumerate()
        {
            let gate = gpu.clone();
            let report = report.clone();
            jobs.push(tokio::spawn(async move {
                gate.run(engine, class, 1, async move {
                    report.send(index).unwrap();
                })
                .await
                .unwrap();
            }));
            wait_until(|| {
                gpu.load(Engine::Recognition).pending_jobs
                    + gpu.load(Engine::Synthesis).pending_jobs
                    == index + 1
            })
            .await;
        }
        release.send(()).unwrap();
        for expected in [2, 1, 4, 0, 3] {
            assert_eq!(
                timeout(Duration::from_secs(3), reports.recv())
                    .await
                    .unwrap(),
                Some(expected)
            );
        }
        active.await.unwrap();
        for job in jobs {
            job.await.unwrap();
        }
    }

    #[tokio::test]
    async fn failed_synthesis_does_not_close_recognition() {
        let gpu = Gpu::start().unwrap();
        let failed = gpu
            .run(Engine::Synthesis, Class::ReplyOpening, 1, async {
                Err::<(), _>("worker died")
            })
            .await
            .unwrap();
        assert_eq!(failed, Err("worker died"));
        assert_eq!(
            gpu.run(Engine::Recognition, Class::LiveFinal, 1, async { "final" })
                .await
                .unwrap(),
            "final"
        );
    }
}
