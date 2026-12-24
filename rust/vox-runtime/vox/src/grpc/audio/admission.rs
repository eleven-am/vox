//! Admission of transcription calls: the API key and the two concurrent
//! recording slots are checked before a request body is read.

use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tonic::{service::Interceptor, Request, Status};

use crate::grpc::authenticate;

const RECORDING_SLOTS: usize = 2;

/// Admits a transcription call when its key matches and a recording slot is
/// free, attaching the slot to the request as an [`AdmittedRequest`].
#[derive(Clone)]
pub(in crate::grpc) struct TranscriptionAdmission {
    key: Option<String>,
    slots: Arc<Semaphore>,
}

impl TranscriptionAdmission {
    /// Admission requiring `key` when set.
    pub(super) fn new(key: Option<String>) -> Self {
        Self {
            key,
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
        authenticate(request.metadata(), self.key.as_deref())?;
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
    async fn unauthorized_and_over_capacity_transcription_do_not_poll_the_body() {
        let admission = TranscriptionAdmission::new(Some("example".into()));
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
        for (api_key, expected) in [(None, "16"), (Some("example"), "8")] {
            let held = api_key.map(|_| {
                (0..RECORDING_SLOTS)
                    .map(|_| slots.clone().try_acquire_owned().unwrap())
                    .collect::<Vec<_>>()
            });
            let polled = Arc::new(AtomicBool::new(false));
            let observed = polled.clone();
            let body = Body::from_stream(async_stream::stream! {
                observed.store(true, Ordering::SeqCst);
                yield Ok::<Bytes, std::io::Error>(Bytes::new());
            });
            let mut request = HttpRequest::post("/vox.TranscriptionService/Transcribe");
            if let Some(api_key) = api_key {
                request = request.header("x-api-key", api_key);
            }
            let response = service.call(request.body(body).unwrap()).await.unwrap();
            assert_eq!(response.headers()["grpc-status"], expected);
            assert!(
                !polled.load(Ordering::SeqCst),
                "rejected request body was polled"
            );
            drop(held);
        }
        let request = HttpRequest::post("/vox.TranscriptionService/Transcribe")
            .header("x-api-key", "example")
            .body(Body::from("x"))
            .unwrap();
        assert_eq!(service.call(request).await.unwrap().status(), 200);
        assert_eq!(slots.available_permits(), RECORDING_SLOTS);
    }
}
