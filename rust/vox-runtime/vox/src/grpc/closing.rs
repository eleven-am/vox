//! Ends gRPC response streams that are still open at a deadline: the grace
//! period after shutdown begins, as Python Vox's `grpc_server.stop(grace=5)`
//! does, or the moment a caller's credential expires.
//!
//! A response still waiting for its next message at that point finishes with
//! trailers carrying the reason: `UNAVAILABLE` for shutdown and
//! `UNAUTHENTICATED` for an expired credential. Dropping its body closes the
//! call's output, so the handler task that feeds it stops and the connection
//! can drain.

use std::{
    convert::Infallible,
    future::Future,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};

use axum::http::{Request, Response};
use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};
use pin_project_lite::pin_project;
use tonic::{service::Routes, Status};
use tower::util::{BoxCloneSyncServiceLayer, MapResponseLayer};

use crate::{access::Deadline, shutdown::ShutdownSignal};

/// How long gRPC streams may continue after shutdown begins.
pub(super) const STREAM_GRACE: Duration = Duration::from_secs(5);

/// The boxed server layer [`close_streams`] builds.
pub(super) type CloseStreams = BoxCloneSyncServiceLayer<
    Routes,
    Request<tonic::body::Body>,
    Response<tonic::body::Body>,
    Infallible,
>;

/// The server layer that wraps every response body in [`Closing`].
pub(super) fn close_streams(shutdown: ShutdownSignal) -> CloseStreams {
    BoxCloneSyncServiceLayer::new(MapResponseLayer::new(
        move |response: Response<tonic::body::Body>| {
            response.map(|body| {
                tonic::body::Body::new(Closing::after_shutdown(
                    body,
                    shutdown.clone(),
                    STREAM_GRACE,
                ))
            })
        },
    ))
}

pin_project! {
    /// A response body that ends with a failure status once its closing
    /// future resolves.
    pub(super) struct Closing<B> {
        #[pin]
        body: B,
        closing: Pin<Box<dyn Future<Output = ()> + Send>>,
        status: Status,
        ended: bool,
    }
}

impl<B> Closing<B> {
    /// Wraps `body` so it ends with `status` when `closing` resolves.
    fn new(body: B, closing: impl Future<Output = ()> + Send + 'static, status: Status) -> Self {
        Self {
            body,
            closing: Box::pin(closing),
            status,
            ended: false,
        }
    }

    /// Wraps `body` so it ends `UNAVAILABLE` `grace` after the time `shutdown`
    /// was requested.
    pub(super) fn after_shutdown(body: B, shutdown: ShutdownSignal, grace: Duration) -> Self {
        Self::new(
            body,
            async move {
                tokio::time::sleep_until(shutdown.requested_at().await + grace).await;
            },
            Status::unavailable("server shutting down"),
        )
    }

    /// Wraps `body` so it ends `UNAUTHENTICATED` when `deadline` passes.
    pub(super) fn until(body: B, deadline: Deadline) -> Self {
        Self::new(
            body,
            deadline.passed(),
            Status::unauthenticated("credential expired"),
        )
    }
}

impl<B: Body<Data = Bytes>> Body for Closing<B> {
    type Data = Bytes;
    type Error = B::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, B::Error>>> {
        let this = self.project();
        if *this.ended {
            return Poll::Ready(None);
        }
        if this.closing.as_mut().poll(context).is_pending() {
            return this.body.poll_frame(context);
        }
        *this.ended = true;
        let mut trailers = axum::http::HeaderMap::new();
        if this.status.add_header(&mut trailers).is_err() {
            return Poll::Ready(None);
        }
        Poll::Ready(Some(Ok(Frame::trailers(trailers))))
    }

    fn is_end_stream(&self) -> bool {
        self.ended || self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        if self.ended {
            SizeHint::with_exact(0)
        } else {
            self.body.size_hint()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::future::poll_fn;

    use tokio::sync::mpsc;

    use super::*;
    use crate::shutdown::Shutdown;

    pin_project! {
        struct Channel {
            frames: mpsc::Receiver<Bytes>,
        }
    }

    impl Body for Channel {
        type Data = Bytes;
        type Error = Status;

        fn poll_frame(
            self: Pin<&mut Self>,
            context: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
            self.project()
                .frames
                .poll_recv(context)
                .map(|frame| frame.map(|data| Ok(Frame::data(data))))
        }
    }

    async fn next(body: &mut Pin<Box<Closing<Channel>>>) -> Option<Frame<Bytes>> {
        poll_fn(|context| body.as_mut().poll_frame(context))
            .await
            .map(Result::unwrap)
    }

    #[tokio::test(start_paused = true)]
    async fn an_open_stream_ends_unavailable_after_the_grace_period() {
        let shutdown = Shutdown::new();
        let (frames, receiver) = mpsc::channel(1);
        let mut body = Box::pin(Closing::after_shutdown(
            Channel { frames: receiver },
            shutdown.signal(),
            STREAM_GRACE,
        ));
        frames.send(Bytes::from_static(b"first")).await.unwrap();
        assert_eq!(next(&mut body).await.unwrap().into_data().unwrap(), "first");

        shutdown.request();
        let requested = tokio::time::Instant::now();
        frames
            .send(Bytes::from_static(b"during grace"))
            .await
            .unwrap();
        assert_eq!(
            next(&mut body).await.unwrap().into_data().unwrap(),
            "during grace"
        );
        let trailers = next(&mut body).await.unwrap().into_trailers().unwrap();
        assert_eq!(requested.elapsed(), STREAM_GRACE);
        assert_eq!(trailers["grpc-status"], "14");
        assert!(body.is_end_stream());
        assert!(next(&mut body).await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn a_stream_without_shutdown_stays_open() {
        let (_frames, receiver) = mpsc::channel(1);
        let mut body = Box::pin(Closing::after_shutdown(
            Channel { frames: receiver },
            ShutdownSignal::never(),
            STREAM_GRACE,
        ));
        let waited = tokio::time::timeout(Duration::from_secs(60), next(&mut body)).await;
        assert!(waited.is_err());
    }

    struct Endless;

    impl Body for Endless {
        type Data = Bytes;
        type Error = Status;

        fn poll_frame(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
            Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(b"busy")))))
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_stream_that_is_always_ready_still_ends_at_its_deadline() {
        let now = std::time::SystemTime::now();
        let deadline = Deadline::of(
            Some(now + Duration::from_secs(5)),
            now,
            Duration::from_secs(3600),
        );
        let mut body = Box::pin(Closing::until(Endless, deadline));
        for _ in 0..3 {
            let frame = poll_fn(|context| body.as_mut().poll_frame(context)).await;
            assert!(frame.unwrap().unwrap().is_data());
        }
        tokio::time::advance(Duration::from_secs(6)).await;
        let frame = poll_fn(|context| body.as_mut().poll_frame(context)).await;
        let trailers = frame.unwrap().unwrap().into_trailers().unwrap();
        assert_eq!(trailers["grpc-status"], "16");
        assert!(body.is_end_stream());
    }
}
