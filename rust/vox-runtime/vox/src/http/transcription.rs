use std::{fs::File, sync::Arc, time::Duration};

use axum::{
    extract::{
        multipart::{Field, MultipartError, MultipartRejection},
        Multipart, State,
    },
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use tokio::{io::AsyncWriteExt, sync::Semaphore, time::timeout};

use super::{ApiError, App};
use crate::speech::{Error, RecordingRequest};

const SMALL_FIELD_BYTES: usize = 1024;
const MULTIPART_OVERHEAD_BYTES: usize = 64 * 1024;
const MAX_UPLOADS: usize = 2;
const UPLOAD_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Clone)]
pub(super) struct Uploads {
    slots: Arc<Semaphore>,
    bytes: usize,
}

impl Uploads {
    pub(super) fn new(bytes: usize) -> Self {
        Self {
            slots: Arc::new(Semaphore::new(MAX_UPLOADS)),
            bytes,
        }
    }

    pub(super) fn body_limit(&self) -> usize {
        self.bytes + MULTIPART_OVERHEAD_BYTES
    }
}

pub(super) async fn transcribe(
    State(app): State<App>,
    form: Result<Multipart, MultipartRejection>,
) -> Result<Response, ApiError> {
    let form =
        form.map_err(|_| ApiError::invalid("Expected multipart/form-data with an audio file"))?;
    let _slot = app.uploads.slots.try_acquire().map_err(|_| Error::Busy)?;
    let upload = timeout(UPLOAD_TIMEOUT, read_upload(form, app.uploads.bytes))
        .await
        .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "Audio upload timed out"))??;
    let transcript = app.vox.transcribe_audio(upload.recording).await?;
    Ok(if upload.plain_text {
        transcript.text.into_response()
    } else {
        Json(transcript).into_response()
    })
}

struct AudioUpload {
    recording: RecordingRequest,
    plain_text: bool,
}

async fn read_upload(mut form: Multipart, limit: usize) -> Result<AudioUpload, ApiError> {
    let mut file = None;
    let mut model = None;
    let mut format = None;
    let mut language_seen = false;
    let mut speech_context = None;
    let mut temperature = None;
    let mut stream = None;
    while let Some(field) = form.next_field().await.map_err(multipart_error)? {
        match field.name() {
            Some("file") if file.is_none() => file = Some(spool(field, limit).await?),
            Some("model") if model.is_none() => model = Some(small_text(field).await?),
            Some("response_format") if format.is_none() => format = Some(small_text(field).await?),
            Some("language") if !language_seen => {
                small_text(field).await?;
                language_seen = true;
            }
            Some("speech_context") if speech_context.is_none() => {
                speech_context = Some(form_boolean(&small_text(field).await?)?);
            }
            Some("temperature") if temperature.is_none() => {
                temperature = Some(small_text(field).await?);
                let temperature = temperature
                    .as_deref()
                    .and_then(|text| text.parse::<f32>().ok())
                    .ok_or_else(|| ApiError::invalid("Invalid transcription temperature"))?;
                crate::speech::validate_recognition_temperature(temperature)?;
            }
            Some("stream") if stream.is_none() => {
                stream = Some(small_text(field).await?);
                if form_boolean(stream.as_deref().unwrap_or_default())? {
                    return Err(ApiError::invalid(
                        "Transcription streaming is not supported on this endpoint",
                    ));
                }
            }
            _ => {
                return Err(ApiError::invalid(
                    "Unsupported or duplicate transcription field",
                ))
            }
        }
    }
    let file = file.ok_or_else(|| ApiError::invalid("An audio file is required"))?;
    let plain_text = match format.as_deref() {
        None | Some("json") => false,
        Some("text") => true,
        _ => {
            return Err(ApiError::invalid(
                "Supported transcription formats are json and text",
            ))
        }
    };
    let speech_context = speech_context.unwrap_or(false);
    if plain_text && speech_context {
        return Err(ApiError::invalid(
            "speech_context requires a structured JSON response format",
        ));
    }
    Ok(AudioUpload {
        recording: RecordingRequest {
            file,
            model: model.unwrap_or_default(),
            speech_context,
        },
        plain_text,
    })
}

fn form_boolean(value: &str) -> Result<bool, ApiError> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" | "on" | "yes" | "y" | "t" => Ok(true),
        "false" | "0" | "off" | "no" | "n" | "f" => Ok(false),
        _ => Err(ApiError::invalid("Expected a boolean form value")),
    }
}

async fn spool(mut field: Field<'_>, limit: usize) -> Result<File, ApiError> {
    let file = tempfile::tempfile().map_err(|_| Error::Internal)?;
    let mut file = tokio::fs::File::from_std(file);
    let mut length: usize = 0;
    while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
        length = length.saturating_add(chunk.len());
        if length > limit {
            return Err(ApiError::too_large());
        }
        file.write_all(&chunk).await.map_err(|_| Error::Internal)?;
    }
    if length == 0 {
        return Err(ApiError::invalid("An audio file must not be empty"));
    }
    file.flush().await.map_err(|_| Error::Internal)?;
    Ok(file.into_std().await)
}

async fn small_text(mut field: Field<'_>) -> Result<String, ApiError> {
    let mut value = Vec::new();
    while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
        if value.len().saturating_add(chunk.len()) > SMALL_FIELD_BYTES {
            return Err(ApiError::too_large());
        }
        value.extend_from_slice(&chunk);
    }
    String::from_utf8(value).map_err(|_| ApiError::invalid("Expected UTF-8 form field"))
}

fn multipart_error(error: MultipartError) -> ApiError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        ApiError::too_large()
    } else {
        ApiError::invalid("Malformed audio upload")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, extract::FromRequest};
    use std::io::Read;

    async fn multipart(parts: &str) -> Multipart {
        let body = format!("{parts}--vox--\r\n");
        let request = axum::http::Request::builder()
            .header("content-type", "multipart/form-data; boundary=vox")
            .body(Body::from(body))
            .unwrap();
        Multipart::from_request(request, &()).await.unwrap()
    }

    const FILE: &str = "--vox\r\nContent-Disposition: form-data; name=\"file\"; filename=\"talk.m4a\"\r\n\r\nhello\r\n";

    #[tokio::test]
    async fn multipart_accepts_model_and_format_after_the_file_and_returns_an_owned_seekable_file()
    {
        let parts = format!(
            "{FILE}--vox\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nparakeet-stt:tdt-0.6b-v3\r\n\
            --vox\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n"
        );
        let mut upload = read_upload(multipart(&parts).await, 5).await.unwrap();
        assert!(upload.plain_text);
        assert_eq!(upload.recording.model, "parakeet-stt:tdt-0.6b-v3");
        std::io::Seek::rewind(&mut upload.recording.file).unwrap();
        let mut bytes = Vec::new();
        upload.recording.file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"hello");
    }

    #[tokio::test]
    async fn file_limit_applies_before_decode_and_duplicate_files_are_rejected() {
        let oversized = read_upload(multipart(FILE).await, 4).await.err().unwrap();
        assert_eq!(oversized.status, StatusCode::PAYLOAD_TOO_LARGE);
        let duplicate = format!("{FILE}{FILE}");
        let error = read_upload(multipart(&duplicate).await, 5)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn unsupported_transcription_options_are_not_silently_ignored() {
        let parts = format!(
            "{FILE}--vox\r\nContent-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nword\r\n"
        );
        let result = read_upload(multipart(&parts).await, 5).await;
        assert_eq!(result.err().unwrap().status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn speech_context_requires_structured_json_and_defaults_off() {
        let upload = read_upload(multipart(FILE).await, 5).await.unwrap();
        assert!(!upload.recording.speech_context);
        let context = format!(
            "{FILE}--vox\r\nContent-Disposition: form-data; name=\"speech_context\"\r\n\r\ntrue\r\n"
        );
        let upload = read_upload(multipart(&context).await, 5).await.unwrap();
        assert!(upload.recording.speech_context);
        let text = format!(
            "{context}--vox\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n"
        );
        let error = read_upload(multipart(&text).await, 5).await.err().unwrap();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        let serialized = serde_json::to_value(crate::speech::Transcript {
            text: "One sentence.".into(),
            speech_context: None,
        })
        .unwrap();
        assert_eq!(serialized, serde_json::json!({"text":"One sentence."}));
    }
}
