//! How long a stream may outlive the request that opened it.

use std::{
    future::{pending, Future},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The longest a stream runs when its credential does not state an expiry,
/// and the most it is ever given beyond the start of the request.
pub(super) const STREAM_CAP: Duration = Duration::from_secs(60 * 60);

/// The moment a stream ends: the earlier of its credential's expiry and
/// [`STREAM_CAP`] after it began. An open server has no deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deadline(Option<SystemTime>);

/// A stream ran past its [`Deadline`].
#[derive(Debug, PartialEq, Eq)]
pub struct Expired;

impl Deadline {
    /// A deadline that never passes.
    pub const fn unbounded() -> Self {
        Self(None)
    }

    /// The deadline of a stream starting at `now` under a credential that
    /// expires at `credential_expires`, when it states one.
    pub fn of(credential_expires: Option<SystemTime>, now: SystemTime, cap: Duration) -> Self {
        let capped = now + cap;
        Self(Some(
            credential_expires.map_or(capped, |expires| expires.min(capped)),
        ))
    }

    /// The deadline at `millis` since the Unix epoch; `None` is unbounded.
    pub fn from_unix_millis(millis: Option<u64>) -> Self {
        Self(millis.map(|millis| UNIX_EPOCH + Duration::from_millis(millis)))
    }

    /// Milliseconds since the Unix epoch, or `None` when unbounded.
    pub fn unix_millis(self) -> Option<u64> {
        self.0.and_then(|at| {
            at.duration_since(UNIX_EPOCH)
                .ok()
                .and_then(|since| u64::try_from(since.as_millis()).ok())
        })
    }

    /// Seconds since the Unix epoch, or `None` when unbounded.
    pub fn unix_seconds(self) -> Option<u64> {
        self.unix_millis().map(|millis| millis / 1000)
    }

    /// Resolves when the deadline passes, and never when it is unbounded.
    pub async fn passed(self) {
        match self.0 {
            Some(at) => {
                tokio::time::sleep(at.duration_since(SystemTime::now()).unwrap_or_default()).await
            }
            None => pending().await,
        }
    }

    /// Runs `work` until it finishes or the deadline passes, dropping it in
    /// the second case.
    pub async fn limit<T>(self, work: impl Future<Output = T>) -> Result<T, Expired> {
        tokio::select! {
            output = work => Ok(output),
            () = self.passed() => Err(Expired),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: SystemTime = UNIX_EPOCH;

    #[test]
    fn the_earlier_of_the_credential_expiry_and_the_cap_wins() {
        let cap = Duration::from_secs(3600);
        let soon = START + Duration::from_secs(90);
        let late = START + Duration::from_secs(7200);
        assert_eq!(Deadline::of(Some(soon), START, cap).0, Some(soon));
        assert_eq!(Deadline::of(Some(late), START, cap).0, Some(START + cap));
    }

    #[test]
    fn an_unstated_expiry_gets_the_cap() {
        let cap = Duration::from_secs(3600);
        assert_eq!(Deadline::of(None, START, cap).0, Some(START + cap));
    }

    #[test]
    fn unix_time_round_trips() {
        let deadline = Deadline::of(None, START, Duration::from_secs(5));
        assert_eq!(deadline.unix_millis(), Some(5000));
        assert_eq!(Deadline::from_unix_millis(Some(5000)), deadline);
        assert_eq!(Deadline::unbounded().unix_millis(), None);
    }

    #[tokio::test(start_paused = true)]
    async fn limited_work_is_dropped_at_the_deadline_and_unbounded_work_is_not() {
        let deadline = Deadline::of(
            Some(SystemTime::now() + Duration::from_secs(30)),
            SystemTime::now(),
            STREAM_CAP,
        );
        let started = tokio::time::Instant::now();
        let outcome = deadline.limit(pending::<()>()).await;
        assert_eq!(outcome, Err(Expired));
        assert!(started.elapsed() >= Duration::from_secs(29));
        let finished = Deadline::unbounded().limit(async { 7 }).await;
        assert_eq!(finished, Ok(7));
        let waited =
            tokio::time::timeout(Duration::from_secs(86_400), Deadline::unbounded().passed());
        assert!(waited.await.is_err());
    }
}
