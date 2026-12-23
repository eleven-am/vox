//! The single GPU lane shared by speech recognition and synthesis.
//!
//! [`Gpu`] runs one job at a time on its own thread. Live final transcripts
//! and reply openings go first, alternating when both wait, but a waiting
//! background job runs after at most three interactive jobs in a row.

use std::{fmt, future::Future, sync::Arc};

use tokio::{runtime::Builder, sync::oneshot};

mod queue;

use queue::{dispatch, Job, Owner, Queue};

/// The engine a GPU job belongs to, for queue-load reporting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Engine {
    /// Speech recognition.
    Recognition,
    /// Speech synthesis.
    Synthesis,
}

/// A GPU job's scheduling priority.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    /// The final transcript of a live turn, which the conversation waits on.
    LiveFinal,
    /// The first audio of a reply, which the listener waits on.
    ReplyOpening,
    /// Work nobody is waiting on yet, such as model loading or long articles.
    Background,
}

/// Why the GPU lane did not run a job.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuError {
    /// The queue already holds its maximum of waiting jobs.
    Busy,
    /// The lane has shut down.
    Closed,
}

/// A job's result, with optional work to run on the GPU lane after the result
/// has been handed back.
pub struct Outcome<T> {
    value: T,
    after_reply: Option<Box<dyn FnOnce() + Send>>,
}

impl<T> Outcome<T> {
    /// A result with nothing to run afterwards.
    pub fn success(value: T) -> Self {
        Self {
            value,
            after_reply: None,
        }
    }

    /// A result followed by `after_reply`, which runs on the lane after
    /// `value` has been sent to the caller and before the next job starts.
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

/// One engine's share of the GPU lane.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct QueueLoad {
    /// Jobs waiting to run.
    pub pending_jobs: usize,
    /// Work units of the waiting jobs.
    pub pending_units: usize,
    /// Work units of this engine's running job, or zero.
    pub running_units: usize,
    /// Whether the lane still accepts jobs.
    pub available: bool,
}

/// A handle to the GPU lane. Clones share it; dropping the last one closes
/// the lane and discards the jobs still waiting.
#[derive(Clone)]
pub struct Gpu(Arc<Owner>);

impl Gpu {
    /// Starts the lane's dispatcher on a new `vox-gpu` thread.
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

    /// Runs `initialize` as a background job and blocks the calling thread
    /// until it finishes. For engine startup outside an async context.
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

    /// Queues `work` and returns its result once it has run.
    ///
    /// `units` sizes the job for [`Gpu::load`]. Fails with
    /// [`GpuError::Busy`] if the queue is full and [`GpuError::Closed`] if the
    /// lane has shut down. Dropping the returned future withdraws a job that
    /// has not started.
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

    /// Like [`Gpu::run`], for work that also leaves follow-up work on the lane
    /// through its [`Outcome`].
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
        let job = Job {
            ticket: Arc::new(()),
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
        let _pending = self.0.queue.push(job)?;
        result.await.map_err(|_| GpuError::Closed)
    }

    /// The current queue load of `engine`'s jobs.
    pub fn load(&self, engine: Engine) -> QueueLoad {
        self.0.queue.load(engine)
    }
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;
