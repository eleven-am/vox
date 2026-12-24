//! The `/v1/audio/transcriptions` endpoint: an OpenAI-style multipart
//! upload transcribed into JSON, text or verbose JSON.

mod form;
mod response;
mod verbose;

use std::{sync::Arc, time::Duration};

use axum::{
    extract::{multipart::MultipartRejection, Multipart, State},
    http::StatusCode,
    response::Response,
};
use tokio::{sync::Semaphore, time::timeout};

use self::{form::read_upload, response::AudioFormat};
use super::{ApiError, App};
use crate::{annotation::Annotation, speech::Error};

const MULTIPART_OVERHEAD_BYTES: usize = 64 * 1024;
const MAX_UPLOADS: usize = 2;
const UPLOAD_TIMEOUT: Duration = Duration::from_secs(300);

/// The shared limits on concurrent audio uploads and their size.
#[derive(Clone)]
pub(super) struct Uploads {
    slots: Arc<Semaphore>,
    bytes: usize,
}

impl Uploads {
    /// Allows two concurrent uploads of at most `bytes` audio bytes each.
    pub(super) fn new(bytes: usize) -> Self {
        Self {
            slots: Arc::new(Semaphore::new(MAX_UPLOADS)),
            bytes,
        }
    }

    /// The largest request body: the audio limit plus multipart overhead.
    pub(super) fn body_limit(&self) -> usize {
        self.byte_limit() + MULTIPART_OVERHEAD_BYTES
    }

    /// The largest accepted audio file in bytes.
    pub(super) fn byte_limit(&self) -> usize {
        self.bytes
    }
}

/// Transcribes an uploaded recording, answering in the requested format.
///
/// Waits up to five minutes for an upload slot and for the upload itself;
/// verbose responses are annotated when annotation is configured.
pub(super) async fn transcribe(
    State(app): State<App>,
    form: Result<Multipart, MultipartRejection>,
) -> Result<Response, ApiError> {
    let form =
        form.map_err(|_| ApiError::invalid("Expected multipart/form-data with an audio file"))?;
    let slot = timeout(UPLOAD_TIMEOUT, app.uploads.slots.acquire())
        .await
        .map_err(|_| Error::Busy)?
        .map_err(|_| Error::Busy)?;
    let upload = timeout(UPLOAD_TIMEOUT, read_upload(form, app.uploads.byte_limit()))
        .await
        .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "Audio upload timed out"))??;
    let transcript = app
        .vox
        .transcribe(upload.recording, upload.format.includes_segments())
        .await?;
    drop(slot);
    let annotation = match &upload.format {
        AudioFormat::Verbose(_) => app.vox.annotate_recording(&transcript).await,
        _ => Annotation::default(),
    };
    Ok(upload.format.respond(transcript, annotation))
}
