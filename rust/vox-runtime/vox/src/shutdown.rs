//! Graceful shutdown on `SIGTERM` or `SIGINT`.
//!
//! On the first termination signal every [`ShutdownSignal`] fires: the
//! servers stop accepting connections and in-flight requests get
//! [`DRAIN_DEADLINE`] to finish, the same budget as Python Vox's default
//! shutdown timeout. A second signal, or the deadline, ends the wait at once.
//! Dropping the server futures does not stop connection tasks the servers
//! already spawned; they keep running until the process exits.

use std::{future::Future, io, time::Duration};

use tokio::{
    signal::unix::{signal, SignalKind},
    sync::watch,
    time::{timeout, Instant},
};
use tokio_stream::{wrappers::SignalStream, Stream, StreamExt};

/// How long in-flight requests may run after a termination signal.
pub const DRAIN_DEADLINE: Duration = Duration::from_secs(30);

/// Owns the shutdown request and bounds how long the servers may drain.
pub struct Shutdown {
    requested: watch::Sender<Option<Instant>>,
}

/// A cloneable view of a [`Shutdown`] that a server or stream waits on.
#[derive(Clone)]
pub struct ShutdownSignal(Option<watch::Receiver<Option<Instant>>>);

impl Shutdown {
    /// A shutdown that has not been requested yet.
    pub fn new() -> Self {
        Self {
            requested: watch::Sender::new(None),
        }
    }

    /// Begins shutdown now, firing every [`ShutdownSignal`]. Later calls keep
    /// the first request's time.
    pub fn request(&self) {
        self.requested.send_if_modified(|requested| {
            let first = requested.is_none();
            requested.get_or_insert_with(Instant::now);
            first
        });
    }

    /// A signal that fires once this shutdown begins.
    pub fn signal(&self) -> ShutdownSignal {
        ShutdownSignal(Some(self.requested.subscribe()))
    }

    /// Runs `servers` until they finish or `signals` yields. After the first
    /// signal every [`ShutdownSignal`] fires and the servers get `deadline` to
    /// drain. Returns the servers' output, or `None` when the deadline passed
    /// or a second signal arrived first; the server futures are then dropped.
    pub async fn run<T>(
        &self,
        servers: impl Future<Output = T>,
        mut signals: impl Stream<Item = ()> + Unpin,
        deadline: Duration,
    ) -> Option<T> {
        tokio::pin!(servers);
        tokio::select! {
            output = &mut servers => return Some(output),
            Some(()) = signals.next() => {}
        }
        tracing::info!(
            "Shutting down; draining in-flight requests for up to {} s",
            deadline.as_secs_f32()
        );
        self.request();
        tokio::select! {
            drained = timeout(deadline, servers) => {
                if drained.is_err() {
                    tracing::warn!("Drain deadline passed; stopping with requests still open");
                }
                drained.ok()
            }
            Some(()) = signals.next() => {
                tracing::warn!("Second termination signal; stopping without waiting for open requests");
                None
            }
        }
    }
}

impl Default for Shutdown {
    fn default() -> Self {
        Self::new()
    }
}

impl ShutdownSignal {
    /// A signal that never fires, for servers run without a shutdown.
    pub fn never() -> Self {
        Self(None)
    }

    /// Resolves once shutdown has been requested.
    pub async fn requested(self) {
        self.requested_at().await;
    }

    /// Resolves with the time shutdown was requested. A [`Shutdown`] dropped
    /// without a request was never requested, so this then never resolves.
    pub async fn requested_at(self) -> Instant {
        let requested = match self.0 {
            Some(mut receiver) => receiver
                .wait_for(Option::is_some)
                .await
                .ok()
                .and_then(|requested| *requested),
            None => None,
        };
        match requested {
            Some(at) => at,
            None => std::future::pending().await,
        }
    }
}

/// Registers for `SIGTERM` and `SIGINT` and returns a stream that yields once
/// per signal received. Fails if the signal handlers cannot be installed.
pub fn termination_signals() -> io::Result<impl Stream<Item = ()> + Send + Unpin + 'static> {
    let terminate = SignalStream::new(signal(SignalKind::terminate())?);
    let interrupt = SignalStream::new(signal(SignalKind::interrupt())?);
    Ok(terminate.merge(interrupt))
}

#[cfg(test)]
mod tests {
    use std::future::{self, IntoFuture};

    use tokio::{net::TcpListener, sync::mpsc};
    use tokio_stream::wrappers::ReceiverStream;

    use super::*;

    fn signals() -> (mpsc::Sender<()>, ReceiverStream<()>) {
        let (sender, receiver) = mpsc::channel(2);
        (sender, ReceiverStream::new(receiver))
    }

    #[tokio::test]
    async fn the_signal_drains_an_http_server_and_returns_its_result() {
        let shutdown = Shutdown::new();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = axum::serve(listener, axum::Router::new())
            .with_graceful_shutdown(shutdown.signal().requested());
        let (send_signal, signals) = signals();
        let run = shutdown.run(server.into_future(), signals, DRAIN_DEADLINE);
        let check = async {
            tokio::net::TcpStream::connect(address).await.unwrap();
            send_signal.send(()).await.unwrap();
        };
        let (output, ()) = tokio::join!(run, check);
        assert!(matches!(output, Some(Ok(()))));
    }

    #[tokio::test]
    async fn servers_that_do_not_drain_are_abandoned_at_the_deadline() {
        let shutdown = Shutdown::new();
        let output = shutdown
            .run(
                future::pending::<()>(),
                tokio_stream::iter([()]),
                Duration::from_millis(20),
            )
            .await;
        assert_eq!(output, None);
    }

    #[tokio::test]
    async fn a_second_signal_abandons_the_drain_at_once() {
        let shutdown = Shutdown::new();
        let (send_signal, signals) = signals();
        send_signal.send(()).await.unwrap();
        send_signal.send(()).await.unwrap();
        let output = timeout(
            Duration::from_secs(5),
            shutdown.run(future::pending::<()>(), signals, DRAIN_DEADLINE),
        )
        .await;
        assert_eq!(output, Ok(None));
    }

    #[tokio::test]
    async fn a_shutdown_dropped_without_a_request_never_fires() {
        let signal = Shutdown::new().signal();
        let fired = timeout(Duration::from_millis(50), signal.requested_at()).await;
        assert!(fired.is_err());
    }

    #[tokio::test]
    async fn servers_that_stop_on_their_own_return_without_a_signal() {
        let shutdown = Shutdown::new();
        let signal = shutdown.signal();
        let output = shutdown
            .run(future::ready(7), tokio_stream::pending(), DRAIN_DEADLINE)
            .await;
        assert_eq!(output, Some(7));
        assert!(signal.0.unwrap().borrow().is_none());
    }
}
