//! Recovery policy shared by every client of a CUDA worker process.
//!
//! A worker answers each request with output, a rejection of that one request,
//! or a failure. [`Failure::classify`] tells a client whether the worker that
//! served a failed request is still usable, may be restarted, or is broken, and
//! [`RestartBudget`] bounds restarts between successful requests.

use std::io;

/// What a failed worker request means for the worker that served it.
#[derive(Debug)]
pub enum Failure {
    /// The worker refused this request and stays usable for the next one.
    Rejected(String),
    /// The worker exited, closed its pipe or missed its deadline; a restart may recover it.
    Interrupted(io::Error),
    /// The worker reported an internal failure or broke the protocol; it must not serve again.
    Broken(io::Error),
}

impl Failure {
    /// Classifies an error returned by a worker request.
    ///
    /// A rejection reply arrives as [`io::ErrorKind::InvalidInput`]; end of
    /// output, a broken pipe and a timeout mean the process was interrupted;
    /// anything else means it is broken.
    pub fn classify(error: io::Error) -> Self {
        match error.kind() {
            io::ErrorKind::InvalidInput => Self::Rejected(error.to_string()),
            io::ErrorKind::UnexpectedEof | io::ErrorKind::BrokenPipe | io::ErrorKind::TimedOut => {
                Self::Interrupted(error)
            }
            _ => Self::Broken(error),
        }
    }
}

/// Allows one worker restart until the worker serves a request successfully again.
#[derive(Debug, Default)]
pub struct RestartBudget {
    spent: bool,
}

impl RestartBudget {
    /// Spends the budget, returning whether a restart is allowed.
    pub fn take(&mut self) -> bool {
        !std::mem::replace(&mut self.spent, true)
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
        let rejected = io::Error::new(io::ErrorKind::InvalidInput, "silent audio");
        assert!(
            matches!(Failure::classify(rejected), Failure::Rejected(reason) if reason == "silent audio")
        );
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
        assert!(matches!(
            Failure::classify(io::Error::other("worker failed")),
            Failure::Broken(_)
        ));
    }

    #[test]
    fn the_restart_budget_is_spent_once_and_rearmed_by_success() {
        let mut budget = RestartBudget::default();
        assert!(budget.take());
        assert!(!budget.take());
        budget.succeeded();
        assert!(budget.take());
    }
}
