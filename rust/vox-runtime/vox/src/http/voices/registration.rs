//! `POST /v1/audio/voices`: registering a cloned voice from a consented
//! multipart upload.

use std::time::Duration;

use axum::{
    extract::{
        multipart::{MultipartError, MultipartRejection},
        Multipart, State,
    },
    http::StatusCode,
    Json,
};
use serde::Serialize;
use tokio::time::timeout;

use super::store;
use crate::{
    http::{ApiError, App},
    voices::{NewVoice, Registration, MAX_METADATA_BYTES, MAX_SOURCE_BYTES},
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// The registered voice and when it was created.
#[derive(Serialize)]
pub(super) struct CreatedVoice {
    id: String,
    name: String,
    language: Option<String>,
    gender: Option<String>,
    is_cloned: bool,
    created_at: i64,
}

/// Reads the registration form within 30 seconds and saves the voice.
/// Fails without voice storage, consent, a name or an audio sample.
pub(super) async fn create(
    State(app): State<App>,
    form: Result<Multipart, MultipartRejection>,
) -> Result<Json<CreatedVoice>, ApiError> {
    let store = store(&app)?;
    let form = form.map_err(|_| ApiError::invalid("Expected multipart/form-data"))?;
    let voice = timeout(
        REQUEST_TIMEOUT,
        read_registration(form, MAX_SOURCE_BYTES.min(app.uploads.byte_limit())),
    )
    .await
    .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "Voice upload timed out"))??;
    let Registration { voice, created_at } = store.register(voice).await?;
    Ok(Json(CreatedVoice {
        id: voice.id,
        name: voice.name,
        language: voice.language,
        gender: voice.gender,
        is_cloned: voice.is_cloned,
        created_at,
    }))
}

async fn read_registration(mut form: Multipart, audio_bytes: usize) -> Result<NewVoice, ApiError> {
    let mut name = None;
    let mut audio = None;
    let mut language = None;
    let mut gender = None;
    let mut reference_text = None;
    let mut consent = None;
    while let Some(mut field) = form.next_field().await.map_err(multipart_error)? {
        let (received, limit) = match field.name() {
            Some("audio_sample") => (&mut audio, audio_bytes),
            Some("name") => (&mut name, MAX_METADATA_BYTES),
            Some("language") => (&mut language, MAX_METADATA_BYTES),
            Some("gender") => (&mut gender, MAX_METADATA_BYTES),
            Some("reference_text") => (&mut reference_text, MAX_METADATA_BYTES),
            Some("consent_attested") => (&mut consent, MAX_METADATA_BYTES),
            _ => continue,
        };
        if received.is_some() {
            return Err(ApiError::invalid("Duplicate voice upload field"));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
            if bytes.len().saturating_add(chunk.len()) > limit {
                return Err(ApiError::too_large());
            }
            bytes.extend_from_slice(&chunk);
        }
        *received = Some(bytes);
    }
    let text = |bytes: Option<Vec<u8>>| bytes.map(voice_field).transpose();
    let (name, language, gender, reference_text) = (
        text(name)?,
        text(language)?,
        text(gender)?,
        text(reference_text)?,
    );
    if consent.as_deref() != Some(b"true".as_slice()) {
        return Err(ApiError::invalid(
            "Explicit consent_attested=true is required",
        ));
    }
    Ok(NewVoice {
        name: name.ok_or_else(|| ApiError::invalid("Voice name is required"))?,
        audio: audio.ok_or_else(|| ApiError::invalid("An audio_sample is required"))?,
        language,
        gender,
        reference_text,
    })
}

fn voice_field(bytes: Vec<u8>) -> Result<String, ApiError> {
    String::from_utf8(bytes).map_err(|_| ApiError::invalid("Voice fields must be UTF-8"))
}

fn multipart_error(error: MultipartError) -> ApiError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        ApiError::too_large()
    } else {
        ApiError::invalid("Malformed voice upload")
    }
}

#[cfg(test)]
mod tests {
    use axum::{body::Body, extract::FromRequest, http::header};

    use super::*;

    fn field(name: &str, value: &str) -> String {
        format!("--vox\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n")
    }

    async fn multipart(fields: &[(&str, &str)]) -> Multipart {
        let body = fields
            .iter()
            .map(|(name, value)| field(name, value))
            .collect::<String>();
        let request = axum::http::Request::builder()
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=vox")
            .body(Body::from(format!("{body}--vox--\r\n")))
            .unwrap();
        Multipart::from_request(request, &()).await.unwrap()
    }

    #[tokio::test]
    async fn registration_accepts_python_metadata_only_with_consent() {
        let fields = [
            ("name", "Reference"),
            ("audio_sample", "encoded"),
            ("language", "en-gb"),
            ("gender", "female"),
            ("reference_text", "A test phrase."),
            ("consent_attested", "true"),
        ];
        let voice = read_registration(multipart(&fields).await, 7)
            .await
            .unwrap();
        assert_eq!(voice.audio, b"encoded");
        assert_eq!(voice.language.as_deref(), Some("en-gb"));
        assert_eq!(voice.gender.as_deref(), Some("female"));
        assert_eq!(voice.reference_text.as_deref(), Some("A test phrase."));
        let error = read_registration(multipart(&fields[..5]).await, 7)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        let error = read_registration(multipart(&fields).await, 6)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status, StatusCode::PAYLOAD_TOO_LARGE);
        let mut extra = fields.to_vec();
        extra.push(("description", "ignored like Python's form handling"));
        assert!(read_registration(multipart(&extra).await, 7).await.is_ok());
        let mut refused = fields.to_vec();
        refused[5] = ("consent_attested", "false");
        let error = read_registration(multipart(&refused).await, 7)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        let mut duplicate = fields.to_vec();
        duplicate.push(("language", "fr"));
        let error = read_registration(multipart(&duplicate).await, 7)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
    }
}
