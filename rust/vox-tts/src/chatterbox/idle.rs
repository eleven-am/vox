//! Unloading the Chatterbox worker once no request has used it for its idle limit.

use std::sync::{Arc, Weak};

use tokio::{
    sync::{watch, Mutex},
    time::{sleep_until, Instant},
};

use super::process::ChatterboxWorker;

/// Waits for each idle deadline in `activity` and unloads the worker when it
/// passes without newer activity or a phrase still holding the worker.
///
/// Returns once the adapter is dropped.
pub(super) async fn reap_idle(
    worker: Weak<Mutex<ChatterboxWorker>>,
    mut activity: watch::Receiver<Option<Instant>>,
) {
    loop {
        let deadline = *activity.borrow_and_update();
        match deadline {
            None => {
                if activity.changed().await.is_err() {
                    return;
                }
            }
            Some(deadline) => tokio::select! {
                biased;
                changed = activity.changed() => if changed.is_err() { return },
                _ = sleep_until(deadline) => {
                    let Some(owner) = worker.upgrade() else { return };
                    let mut worker = owner.lock().await;
                    if *activity.borrow() != Some(deadline) {
                        continue;
                    }
                    if Arc::strong_count(&worker.phrase_leases) > 1 {
                        let Some(retry) = worker.config.idle_deadline() else { return };
                        drop(worker);
                        tokio::select! {
                            changed = activity.changed() => if changed.is_err() { return },
                            _ = sleep_until(retry) => (),
                        }
                        continue;
                    }
                    let _ = worker.stop_process().await;
                    drop(worker);
                    if activity.changed().await.is_err() {
                        return;
                    }
                }
            },
        }
    }
}
