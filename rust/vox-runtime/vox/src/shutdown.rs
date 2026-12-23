//! Graceful shutdown on `SIGTERM` or `SIGINT`.
//!
//! When a termination signal arrives the servers stop accepting connections
//! and in-flight requests get [`DRAIN_DEADLINE`] to finish, the same budget as
//! Python Vox's default shutdown timeout. Connections still open at the
//! deadline are dropped.

use std::{future::Future, io, time::Duration};

use tokio::{
    signal::unix::{signal, SignalKind},
    sync::watch,
    time::timeout,
};

/// How long in-flight requests may run after a termination signal.
pub const DRAIN_DEADLINE: Duration = Duration::from_secs(30);

/// Tells the servers when to stop accepting connections and bounds their drain.
pub struct Shutdown {
    requested: watch::Sender<bool>,
}

impl Shutdown {
    /// A shutdown that has not been requested yet.
    pub fn new() -> Self {
        Self {
            requested: watch::Sender::new(false),
        }
    }

    /// A future that resolves once shutdown begins, for a server's graceful
    /// shutdown hook.
    pub fn requested(&self) -> impl Future<Output = ()> + Send + 'static {
        let mut receiver = self.requested.subscribe();
        async move {
            let _ = receiver.wait_for(|requested| *requested).await;
        }
    }

    /// Runs `servers` until they finish or `signal` resolves. After the
    /// signal, every [`Shutdown::requested`] future resolves and the servers
    /// get `deadline` to drain. Returns the servers' output, or `None` when
    /// the deadline passed first and the servers were dropped.
    pub async fn run<T>(
        &self,
        servers: impl Future<Output = T>,
        signal: impl Future<Output = ()>,
        deadline: Duration,
    ) -> Option<T> {
        tokio::pin!(servers);
        tokio::select! {
            output = &mut servers => return Some(output),
            () = signal => {}
        }
        tracing::info!(
            "Shutting down; draining in-flight requests for up to {} s",
            deadline.as_secs_f32()
        );
        self.requested.send_replace(true);
        let drained = timeout(deadline, servers).await.ok();
        if drained.is_none() {
            tracing::warn!("Drain deadline passed; closing the remaining connections");
        }
        drained
    }
}

impl Default for Shutdown {
    fn default() -> Self {
        Self::new()
    }
}

/// Registers for `SIGTERM` and `SIGINT` and returns a future that resolves on
/// the first of them. Fails if the signal handlers cannot be installed.
pub fn termination_signal() -> io::Result<impl Future<Output = ()> + Send + 'static> {
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    Ok(async move {
        tokio::select! {
            _ = terminate.recv() => {}
            _ = interrupt.recv() => {}
        }
    })
}

#[cfg(test)]
mod tests {
    use std::future::{self, IntoFuture};

    use tokio::{net::TcpListener, sync::oneshot};

    use super::*;

    #[tokio::test]
    async fn the_signal_drains_an_http_server_and_returns_its_result() {
        let shutdown = Shutdown::new();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server =
            axum::serve(listener, axum::Router::new()).with_graceful_shutdown(shutdown.requested());
        let (send_signal, signal) = oneshot::channel::<()>();
        let run = shutdown.run(
            server.into_future(),
            async { signal.await.unwrap() },
            DRAIN_DEADLINE,
        );
        let check = async {
            tokio::net::TcpStream::connect(address).await.unwrap();
            send_signal.send(()).unwrap();
        };
        let (output, ()) = tokio::join!(run, check);
        assert!(matches!(output, Some(Ok(()))));
        assert!(tokio::net::TcpStream::connect(address).await.is_err());
    }

    #[tokio::test]
    async fn servers_that_do_not_drain_are_dropped_at_the_deadline() {
        let shutdown = Shutdown::new();
        let output = shutdown
            .run(
                future::pending::<()>(),
                future::ready(()),
                Duration::from_millis(20),
            )
            .await;
        assert_eq!(output, None);
    }

    #[tokio::test]
    async fn servers_that_stop_on_their_own_return_without_a_signal() {
        let shutdown = Shutdown::new();
        let output = shutdown
            .run(future::ready(7), future::pending(), DRAIN_DEADLINE)
            .await;
        assert_eq!(output, Some(7));
        assert!(!*shutdown.requested.borrow());
    }
}
