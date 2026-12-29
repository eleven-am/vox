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

#[cfg(unix)]
async fn worker() -> Worker {
    let script = r#"printf 'vox: cuda startup complete\n' >&2
        printf '{"status":"ready"}\n'
        read request"#;
    Worker::start(
        std::path::Path::new("/bin/sh"),
        vec!["-c".into(), script.into()],
        0,
    )
    .await
    .expect("start fixture worker")
}

#[cfg(unix)]
async fn interrupt(
    recovery: &mut Recovery,
    startup: impl std::future::Future<Output = Result<Worker, &'static str>> + Send + 'static,
) {
    let failure = Failure::Interrupted(io::Error::other("exited"));
    let granted = Replacement::fresh()
        .start(recovery, &failure, startup)
        .await
        .expect("reap worker");
    assert!(granted, "first interruption should grant a replacement");
}

#[cfg(unix)]
#[tokio::test]
async fn stopped_restart_wakes_waiters_without_a_second_worker_request() {
    let (mut recovery, ready) = Recovery::running(worker().await);
    interrupt(&mut recovery, async { panic!("fixture startup panicked") }).await;
    let result = tokio::time::timeout(
        Duration::from_secs(1),
        ready.retry_once(Err("interrupted"), |_| true, |_| async { Ok(()) }),
    )
    .await;
    assert!(
        matches!(result, Ok(Err("interrupted"))),
        "stopped startup: got {result:?}, want original failure immediately"
    );
    assert!(
        matches!(
            recovery.serving_worker().await,
            Err(Unavailable::Stopped(_))
        ),
        "a stopped task must stay distinct from a startup error"
    );
    assert!(
        matches!(recovery.resident, Resident::Failed),
        "a stopped task should leave the resident failed"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn a_pending_restart_serves_only_after_the_replacement_is_ready() {
    let (mut recovery, ready) = Recovery::running(worker().await);
    let (release, wait) = tokio::sync::oneshot::channel();
    interrupt(&mut recovery, async move {
        wait.await.expect("release restart");
        Ok(worker().await)
    })
    .await;
    assert!(
        matches!(
            recovery.serving_worker().await,
            Err(Unavailable::Restarting)
        ),
        "pending restart must not serve the old worker"
    );
    release.send(()).expect("restart is waiting");
    let result = ready
        .retry_once(Err("interrupted"), |_| true, |_| async { Ok(()) })
        .await;
    assert_eq!(result, Ok(()), "ready worker should allow replay");
    assert!(
        recovery.serving_worker().await.is_ok(),
        "replacement should serve"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn startup_failure_is_reported_once_then_the_worker_is_closed() {
    let (mut recovery, ready) = Recovery::running(worker().await);
    interrupt(&mut recovery, async { Err("startup failed") }).await;
    let result = ready
        .retry_once(Err("interrupted"), |_| true, |_| async { Ok(()) })
        .await;
    assert_eq!(
        result,
        Err("interrupted"),
        "startup failure must not replay"
    );
    assert!(
        matches!(recovery.serving_worker().await, Err(Unavailable::Startup(reason)) if reason == "startup failed"),
        "startup error should reach the first caller"
    );
    assert!(
        matches!(recovery.serving_worker().await, Err(Unavailable::Closed)),
        "failed resident should stay closed"
    );
}

#[tokio::test]
async fn an_interrupted_replay_is_never_retried_again() {
    let (_state, ready) = watch::channel(WorkerState::Ready);
    let result = Readiness(ready)
        .retry_once(Err::<(), _>("first"), |_| true, |_| async { Err("second") })
        .await;
    assert_eq!(
        result,
        Err("second"),
        "the only replay should return its failure"
    );
}
