//! Recovery policy shared by every client of a CUDA worker process.
//!
//! A worker answers each request with output, a [`Refusal`], or nothing at all.
//! [`Failure::classify`] tells a client whether the worker that served a failed
//! request is still usable, may be restarted, or is broken, and
//! [`RestartBudget::allows_restart`] decides whether a stopped worker is
//! restarted.

use std::{error, fmt, io, time::Duration};
use tokio::sync::watch;

const RECOVERY_WAIT: Duration = Duration::from_secs(8);

/// The lifecycle of a worker during replacement.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WorkerState {
    /// Ready to serve inference requests.
    Ready,
    /// Reaping or starting the process.
    Restarting,
    /// No replacement could be started.
    Failed,
}

impl WorkerState {
    /// Publishes startup success or failure as soon as the restart completes.
    pub fn report<T, E>(sender: &watch::Sender<Self>, result: Result<T, E>) -> Result<T, E> {
        sender.send_replace(if result.is_ok() {
            Self::Ready
        } else {
            Self::Failed
        });
        result
    }
}

/// Observes a worker restart without occupying the GPU lane.
#[derive(Clone)]
pub struct Readiness(watch::Receiver<WorkerState>);

/// One original submission or its sole replay.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Attempt {
    /// The normal request, subject to the worker restart budget.
    Initial,
    /// An interrupted unit resubmitted after the replacement became ready.
    Replay,
}

impl Readiness {
    /// Watches the state reported by the worker owner.
    pub fn observe(state: &watch::Sender<WorkerState>) -> Self {
        Self(state.subscribe())
    }

    /// Whether a worker is serving now.
    pub fn is_ready(&self) -> bool {
        *self.0.borrow() == WorkerState::Ready
    }

    /// Replays an interrupted unit once after restart. A failed restart,
    /// disconnect or eight-second timeout preserves the first error.
    pub async fn retry_once<I: Clone, T, E, F: std::future::Future<Output = Result<T, E>>>(
        mut self,
        input: I,
        mut run: impl FnMut(I, Attempt) -> F,
        interrupted: impl Fn(&E) -> bool,
    ) -> Result<T, E> {
        let first = run(input.clone(), Attempt::Initial).await;
        if !first.as_ref().is_err_and(interrupted) {
            return first;
        }
        let restart = self.0.wait_for(|state| *state != WorkerState::Restarting);
        if matches!(tokio::time::timeout(RECOVERY_WAIT, restart).await,
            Ok(Ok(state)) if *state == WorkerState::Ready)
        {
            run(input, Attempt::Replay).await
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
    pub fn after_replay(&mut self, failure: &Failure, reaped: bool) -> bool {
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
