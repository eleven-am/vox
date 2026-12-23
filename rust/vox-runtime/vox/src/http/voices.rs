use std::{sync::Arc, time::Duration};

use axum::{
    extract::{
        multipart::MultipartRejection, DefaultBodyLimit, Multipart, Path, Query, Request, State,
    },
    http::{header, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{delete, get},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use tokio::{sync::Semaphore, time::timeout};

use super::{check_key, ApiError, App};
use crate::voices::{Error, Metadata, NewVoice, Store, MAX_SOURCE_BYTES};

const FIELD_BYTES: usize = crate::voices::MAX_METADATA_BYTES;
const MULTIPART_OVERHEAD_BYTES: usize = 16 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone)]
struct Access {
    key: Option<Arc<str>>,
    operations: Arc<Semaphore>,
}

pub(super) fn routes(key: Option<Arc<str>>, upload_bytes: usize) -> Router<App> {
    let body_bytes = MAX_SOURCE_BYTES.min(upload_bytes) + MULTIPART_OVERHEAD_BYTES;
    let access = Access {
        key,
        operations: Arc::new(Semaphore::new(4)),
    };
    Router::new()
        .route(
            "/v1/audio/voices",
            get(list)
                .layer(middleware::from_fn_with_state(
                    access.key.clone(),
                    super::authenticate,
                ))
                .merge(
                    axum::routing::post(create)
                        .layer(DefaultBodyLimit::max(body_bytes))
                        .layer(middleware::from_fn_with_state(access.clone(), authorize)),
                ),
        )
        .route(
            "/v1/audio/voices/{id}",
            delete(remove).layer(middleware::from_fn_with_state(access.clone(), authorize)),
        )
        .route(
            "/v1/audio/voices/{id}/reference",
            get(reference).layer(middleware::from_fn_with_state(access, authorize)),
        )
}

async fn authorize(
    State(access): State<Access>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let key = crate::auth::voice_access_key(access.key.as_deref())
        .map_err(|message| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, message))?;
    check_key(Some(key), &request)?;
    let _operation = access.operations.try_acquire().map_err(|_| {
        ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "Voice management capacity is full",
        )
    })?;
    Ok(next.run(request).await)
}

#[derive(Deserialize)]
struct ListQuery {
    model: Option<String>,
}

#[derive(Serialize)]
struct ListedVoices {
    voices: Vec<ListedVoice>,
}

#[derive(Serialize)]
struct ListedVoice {
    id: String,
    name: String,
    language: Option<String>,
    gender: Option<String>,
    description: Option<String>,
    is_cloned: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'static str>,
}

impl ListedVoice {
    fn from_metadata(voice: Metadata, include_model: bool) -> Self {
        Self {
            id: voice.id,
            name: voice.name,
            language: voice.language,
            gender: voice.gender,
            description: voice.description,
            is_cloned: voice.is_cloned,
            model: include_model.then_some(voice.model),
        }
    }
}

async fn list(
    State(app): State<App>,
    query: Result<Query<ListQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<Json<ListedVoices>, ApiError> {
    let Query(query) = query.map_err(|_| ApiError::invalid("Invalid voice query"))?;
    let requested = query.model.as_deref().filter(|model| !model.is_empty());
    let voices = app
        .vox
        .list_voices(requested)
        .await?
        .into_iter()
        .map(|voice| ListedVoice::from_metadata(voice, requested.is_none()))
        .collect();
    Ok(Json(ListedVoices { voices }))
}

#[derive(Serialize)]
struct CreatedVoice {
    id: String,
    name: String,
    language: Option<String>,
    gender: Option<String>,
    is_cloned: bool,
    created_at: i64,
}

async fn create(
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
    let crate::voices::Registration { voice, created_at } = store.register(voice).await?;
    Ok(Json(CreatedVoice {
        id: voice.id,
        name: voice.name,
        language: voice.language,
        gender: voice.gender,
        is_cloned: voice.is_cloned,
        created_at,
    }))
}

#[derive(Serialize)]
struct DeletedVoice {
    id: String,
    deleted: bool,
}

async fn remove(
    State(app): State<App>,
    Path(id): Path<String>,
) -> Result<Json<DeletedVoice>, ApiError> {
    store(&app)?.delete(&id).await?;
    Ok(Json(DeletedVoice { id, deleted: true }))
}

async fn reference(State(app): State<App>, Path(id): Path<String>) -> Result<Response, ApiError> {
    let wav = store(&app)?.reference_wav(&id).await?;
    let attachment = HeaderValue::from_str(&format!("attachment; filename=\"{id}.wav\""))
        .map_err(|_| ApiError::invalid("Invalid voice ID"))?;
    Ok((
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("audio/wav")),
            (header::CONTENT_DISPOSITION, attachment),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
        wav,
    )
        .into_response())
}
fn store(app: &App) -> Result<&Store, ApiError> {
    app.vox.tts.voice_store().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Voice storage is not configured",
        )
    })
}

async fn read_registration(mut form: Multipart, audio_bytes: usize) -> Result<NewVoice, ApiError> {
    let mut name = None;
    let mut audio = None;
    let mut language = None;
    let mut gender = None;
    let mut reference_text = None;
    let mut consent = false;
    while let Some(mut field) = form.next_field().await.map_err(multipart_error)? {
        let limit = match field.name() {
            Some("audio_sample") if audio.is_none() => audio_bytes,
            Some("name") if name.is_none() => FIELD_BYTES,
            Some("language") if language.is_none() => FIELD_BYTES,
            Some("gender") if gender.is_none() => FIELD_BYTES,
            Some("reference_text") if reference_text.is_none() => FIELD_BYTES,
            Some("consent_attested") if !consent => FIELD_BYTES,
            Some(
                "audio_sample" | "name" | "language" | "gender" | "reference_text"
                | "consent_attested",
            ) => return Err(ApiError::invalid("Duplicate voice upload field")),
            _ => continue,
        };
        let mut bytes = Vec::new();
        while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
            if bytes.len().saturating_add(chunk.len()) > limit {
                return Err(ApiError::too_large());
            }
            bytes.extend_from_slice(&chunk);
        }
        match field.name() {
            Some("audio_sample") => audio = Some(bytes),
            Some("name") => name = Some(voice_field(bytes)?),
            Some("language") => language = Some(voice_field(bytes)?),
            Some("gender") => gender = Some(voice_field(bytes)?),
            Some("reference_text") => reference_text = Some(voice_field(bytes)?),
            _ if bytes == b"true" => consent = true,
            _ => {
                return Err(ApiError::invalid(
                    "Explicit consent_attested=true is required",
                ))
            }
        }
    }
    if !consent {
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

fn multipart_error(error: axum::extract::multipart::MultipartError) -> ApiError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        ApiError::too_large()
    } else {
        ApiError::invalid("Malformed voice upload")
    }
}

impl From<Error> for ApiError {
    fn from(error: Error) -> Self {
        match error {
            Error::Invalid(reason) => Self::invalid(reason),
            Error::ModelSelection(error) => error.into(),
            Error::Missing => Self::new(StatusCode::NOT_FOUND, "Unknown voice ID"),
            Error::Full => Self::new(StatusCode::CONFLICT, "The voice store is full"),
            Error::Busy => Self::new(StatusCode::TOO_MANY_REQUESTS, "Voice storage is busy"),
            Error::Unavailable => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "Voice storage is unavailable",
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, extract::FromRequest};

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
        let mut duplicate = fields.to_vec();
        duplicate.push(("language", "fr"));
        let error = read_registration(multipart(&duplicate).await, 7)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
    }
}
