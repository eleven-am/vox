//! Admission of transcription calls: the two concurrent recording slots are
//! taken before a request body is read.

use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tonic::{service::Interceptor, Request, Status};

const RECORDING_SLOTS: usize = 2;

/// Admits a transcription call when a recording slot is free, attaching the
/// slot to the request as an [`AdmittedRequest`].
#[derive(Clone)]
pub(in crate::grpc) struct TranscriptionAdmission {
    slots: Arc<Semaphore>,
}

impl TranscriptionAdmission {
    /// Admission with every recording slot free.
    pub(super) fn new() -> Self {
        Self {
            slots: Arc::new(Semaphore::new(RECORDING_SLOTS)),
        }
    }
}

/// The recording slot an admitted call holds until it is dropped.
#[derive(Clone)]
pub(super) struct AdmittedRequest {
    _permit: Arc<OwnedSemaphorePermit>,
}

impl Interceptor for TranscriptionAdmission {
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        let permit =
            self.slots.clone().try_acquire_owned().map_err(|_| {
                Status::resource_exhausted("Transcription request capacity is full")
            })?;
        request.extensions_mut().insert(AdmittedRequest {
            _permit: Arc::new(permit),
        });
        Ok(request)
    }
}

/// Takes the slot [`TranscriptionAdmission`] attached to `request`.
pub(super) fn admitted<T>(request: &mut Request<T>) -> Result<AdmittedRequest, Status> {
    request
        .extensions_mut()
        .remove::<AdmittedRequest>()
        .ok_or_else(|| Status::internal("Missing transcription request admission"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{Body, Bytes},
        http::Request as HttpRequest,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use tonic::service::interceptor::InterceptedService;
    use tower::Service;

    #[tokio::test]
    async fn over_capacity_transcription_does_not_poll_the_body() {
        let admission = TranscriptionAdmission::new();
        let slots = admission.slots.clone();
        let router = axum::Router::new().fallback(|request: HttpRequest<Body>| async {
            let permit = request
                .extensions()
                .get::<AdmittedRequest>()
                .expect("missing admission");
            let _permit = permit.clone();
            let data = axum::body::to_bytes(request.into_body(), 1).await.unwrap();
            assert_eq!(data.as_ref(), b"x");
        });
        let mut service = InterceptedService::new(router, admission);
        let held = (0..RECORDING_SLOTS)
            .map(|_| slots.clone().try_acquire_owned().unwrap())
            .collect::<Vec<_>>();
        let polled = Arc::new(AtomicBool::new(false));
        let observed = polled.clone();
        let body = Body::from_stream(async_stream::stream! {
            observed.store(true, Ordering::SeqCst);
            yield Ok::<Bytes, std::io::Error>(Bytes::new());
        });
        let request = HttpRequest::post("/vox.TranscriptionService/Transcribe")
            .body(body)
            .unwrap();
        let response = service.call(request).await.unwrap();
        assert_eq!(response.headers()["grpc-status"], "8");
        assert!(
            !polled.load(Ordering::SeqCst),
            "rejected request body was polled"
        );
        drop(held);
        let request = HttpRequest::post("/vox.TranscriptionService/Transcribe")
            .body(Body::from("x"))
            .unwrap();
        assert_eq!(service.call(request).await.unwrap().status(), 200);
        assert_eq!(slots.available_permits(), RECORDING_SLOTS);
    }
}
