//! CUDA worker lifecycle and one bounded replay for unpublished work.
//!
//! [`Recovery`] owns the resident worker and its pending restart. [`Replacement`]
//! charges the restart budget once per interrupted request. [`Readiness`]
//! lets [`Readiness::retry_once`] await a replacement outside the GPU lane.
//! Workers without replay can use [`Failure`] and [`RestartBudget`] directly.

use super::Worker;
use std::{error, fmt, io, time::Duration};
use tokio::{sync::watch, task::JoinHandle};

const RECOVERY_WAIT: Duration = Duration::from_secs(8);

/// One queued input with the right to account for its worker failure.
pub struct Submission<T> {
    /// Input consumed on the GPU lane.
    pub input: T,
    /// Single-use restart authorization for this submission.
    pub replacement: Replacement,
}

impl<T> Submission<T> {
    /// Submits new work against the normal restart budget.
    pub fn new(input: T) -> Self {
        Replacement::fresh().submit(input)
    }
}

/// A restart operation bound to a single submission. Only retry_once
/// issues a replacement for work that was already charged.
pub struct Replacement {
    authorize: fn(&mut RestartBudget, &Failure, bool) -> bool,
}

impl Replacement {
    fn fresh() -> Self {
        Self {
            authorize: RestartBudget::allows_restart,
        }
    }

    fn replay() -> Self {
        Self {
            authorize: RestartBudget::after_replay,
        }
    }

    /// Binds the operation to the input queued for this worker.
    pub fn submit<T>(self, input: T) -> Submission<T> {
        Submission {
            input,
            replacement: self,
        }
    }

    /// Reaps the worker before starting a replacement off the GPU lane.
    /// Returns false on denial, or an error if termination is unconfirmed.
    pub async fn start<E: fmt::Display>(
        self,
        recovery: &mut Recovery,
        failure: &Failure,
        startup: impl std::future::Future<Output = Result<Worker, E>> + Send + 'static,
    ) -> io::Result<bool> {
        recovery.state.send_replace(WorkerState::Restarting);
        if !recovery.worker.stop_and_reap().await {
            recovery.state.send_replace(WorkerState::Failed);
            return Err(io::Error::other("worker termination was not confirmed"));
        }
        if !(self.authorize)(&mut recovery.budget, failure, true) {
            recovery.state.send_replace(WorkerState::Failed);
            return Ok(false);
        }
        let state = recovery.state.clone();
        recovery.pending = Some(tokio::spawn(async move {
            let result = startup.await.map_err(|error| error.to_string());
            state.send_replace(if result.is_ok() {
                WorkerState::Ready
            } else {
                WorkerState::Failed
            });
            result
        }));
        Ok(true)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkerState {
    Ready,
    Restarting,
    Failed,
}

/// Why the resident worker cannot serve a request.
#[derive(Debug)]
pub enum Unavailable {
    /// A replacement is still starting.
    Restarting,
    /// Startup failed or its task stopped unexpectedly.
    Startup(String),
    /// No replacement is available.
    Closed,
}

/// Owns the worker, its restart task and the status observed by queued requests.
pub struct Recovery {
    worker: Worker,
    pending: Option<JoinHandle<Result<Worker, String>>>,
    state: watch::Sender<WorkerState>,
    budget: RestartBudget,
}

impl Recovery {
    /// Tracks an initially running worker and returns its readiness observer.
    pub fn running(worker: Worker) -> (Self, Readiness) {
        let (state, ready) = watch::channel(WorkerState::Ready);
        (
            Self {
                worker,
                pending: None,
                state,
                budget: RestartBudget::default(),
            },
            Readiness(ready),
        )
    }

    /// Returns the current worker, installing a completed restart first.
    /// Reports an in-progress restart without waiting on the GPU lane.
    pub async fn worker(&mut self) -> Result<&mut Worker, Unavailable> {
        if let Some(task) = &mut self.pending {
            if !task.is_finished() && *self.state.borrow() == WorkerState::Restarting {
                return Err(Unavailable::Restarting);
            }
            let result = task.await;
            self.pending = None;
            self.worker = result
                .map_err(|error| {
                    self.state.send_replace(WorkerState::Failed);
                    Unavailable::Startup(error.to_string())
                })?
                .map_err(Unavailable::Startup)?;
        }
        match *self.state.borrow() {
            WorkerState::Ready => Ok(&mut self.worker),
            WorkerState::Restarting => Err(Unavailable::Restarting),
            WorkerState::Failed => Err(Unavailable::Closed),
        }
    }

    /// Re-arms the restart budget after a valid response.
    pub fn succeeded(&mut self) {
        self.budget.succeeded();
    }
}

impl Drop for Recovery {
    fn drop(&mut self) {
        if let Some(task) = &self.pending {
            task.abort();
        }
    }
}

/// Observes a worker restart without occupying the GPU lane.
#[derive(Clone)]
pub struct Readiness(watch::Receiver<WorkerState>);

impl Readiness {
    /// Whether the original worker or its replacement is ready to serve.
    pub fn is_ready(&self) -> bool {
        *self.0.borrow() == WorkerState::Ready
    }

    /// Replays an interrupted unit once after restart. A failed restart,
    /// disconnect or eight-second timeout preserves the first error.
    pub async fn retry_once<T, E, F: std::future::Future<Output = Result<T, E>>>(
        mut self,
        first: Result<T, E>,
        interrupted: impl Fn(&E) -> bool,
        replay: impl FnOnce(Replacement) -> F,
    ) -> Result<T, E> {
        if !first.as_ref().is_err_and(interrupted) {
            return first;
        }
        let restart = self.0.wait_for(|state| *state != WorkerState::Restarting);
        if matches!(tokio::time::timeout(RECOVERY_WAIT, restart).await,
            Ok(Ok(state)) if *state == WorkerState::Ready)
        {
            replay(Replacement::replay()).await
        } else {
            first
        }
    }
}

/// A worker's reply refusing one request, carried inside the [`io::Error`]
/// returned by a worker request.
#[derive(Debug)]
pub enum Refusal {
    /// The input of this request cannot be served; the worker keeps serving.
    Rejected(String),
    /// The worker's engine failed; the worker exits after replying.
    Failed(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rejected(reason) => write!(formatter, "worker rejected the request: {reason}"),
            Self::Failed(reason) => write!(formatter, "worker failed: {reason}"),
        }
    }
}

impl error::Error for Refusal {}

/// What a failed worker request means for the worker that served it.
#[derive(Debug)]
pub enum Failure {
    /// The worker refused this request's input and stays usable for the next one.
    Rejected(String),
    /// The worker exited, failed in its engine, closed its pipe or missed its
    /// deadline; a restart may recover it.
    Interrupted(io::Error),
    /// The worker broke the protocol; it must not serve again.
    Broken(io::Error),
}

impl Failure {
    /// Classifies an error returned by a worker request.
    ///
    /// A [`Refusal::Rejected`] reply is a rejection and a [`Refusal::Failed`]
    /// reply an interruption, since the worker exits after sending it. Without a
    /// refusal, end of output, a broken pipe and a timeout mean the process was
    /// interrupted, and anything else means it is broken.
    pub fn classify(error: io::Error) -> Self {
        match error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<Refusal>())
        {
            Some(Refusal::Rejected(reason)) => Self::Rejected(reason.clone()),
            Some(Refusal::Failed(_)) => Self::Interrupted(error),
            None => match error.kind() {
                io::ErrorKind::UnexpectedEof
                | io::ErrorKind::BrokenPipe
                | io::ErrorKind::TimedOut => Self::Interrupted(error),
                _ => Self::Broken(error),
            },
        }
    }
}

/// Charges one strike per interrupted request until the worker succeeds again.
#[derive(Debug, Default)]
pub struct RestartBudget {
    spent: bool,
}

impl RestartBudget {
    /// Decides whether a worker stopped after `failure` is restarted.
    ///
    /// Only an interrupted worker whose exit was confirmed (`reaped`) is
    /// restarted, and only while the budget is unspent; a granted restart
    /// spends it.
    pub fn allows_restart(&mut self, failure: &Failure, reaped: bool) -> bool {
        matches!(failure, Failure::Interrupted(_))
            && reaped
            && !std::mem::replace(&mut self.spent, true)
    }

    /// Replaces a reaped worker lost to the same unpublished piece without
    /// charging that piece a second strike. The next fresh request still has
    /// to succeed before the normal restart budget is rearmed.
    fn after_replay(&mut self, failure: &Failure, reaped: bool) -> bool {
        if !matches!(failure, Failure::Interrupted(_)) || !reaped {
            return false;
        }
        self.spent = true;
        true
    }

    /// Re-arms the budget after a successful request.
    pub fn succeeded(&mut self) {
        self.spent = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failures_are_classified_by_what_they_mean_for_the_worker() {
        let rejected = io::Error::other(Refusal::Rejected("silent audio".into()));
        assert!(
            matches!(Failure::classify(rejected), Failure::Rejected(reason) if reason == "silent audio")
        );
        assert!(matches!(
            Failure::classify(io::Error::other(Refusal::Failed("no audio".into()))),
            Failure::Interrupted(_)
        ));
        for kind in [
            io::ErrorKind::UnexpectedEof,
            io::ErrorKind::BrokenPipe,
            io::ErrorKind::TimedOut,
        ] {
            assert!(matches!(
                Failure::classify(io::Error::new(kind, "ended")),
                Failure::Interrupted(_)
            ));
        }
        for broken in [
            io::Error::other("unexpected reply"),
            io::Error::new(io::ErrorKind::InvalidInput, "invalid length"),
        ] {
            assert!(matches!(Failure::classify(broken), Failure::Broken(_)));
        }
    }

    #[test]
    fn replay_does_not_spend_a_second_strike_or_rearm_the_budget() {
        let failure = Failure::Interrupted(io::Error::other("exited"));
        let mut budget = RestartBudget::default();
        assert!(budget.allows_restart(&failure, true));
        assert!(!budget.after_replay(&failure, false));
        assert!(!budget.after_replay(&Failure::Broken(io::Error::other("invalid PCM")), true));
        assert!(budget.after_replay(&failure, true));
        assert!(!budget.allows_restart(&failure, true));
        budget.succeeded();
        assert!(budget.allows_restart(&failure, true));
    }

    #[test]
    fn only_a_reaped_interrupted_worker_is_restarted_once_per_success() {
        let interrupted = || Failure::Interrupted(io::Error::other("exited"));
        let mut budget = RestartBudget::default();
        assert!(!budget.allows_restart(&Failure::Broken(io::Error::other("bad")), true));
        assert!(!budget.allows_restart(&interrupted(), false));
        assert!(budget.allows_restart(&interrupted(), true));
        assert!(!budget.allows_restart(&interrupted(), true));
        budget.succeeded();
        assert!(budget.allows_restart(&interrupted(), true));
    }
}
