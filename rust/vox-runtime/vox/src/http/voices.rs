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
use vox_tts::MAX_REFERENCE_BYTES;

use super::{check_key, ApiError, App};
use crate::voices::{Error, Metadata, Store};

const FIELD_BYTES: usize = 1024;
const BODY_BYTES: usize = MAX_REFERENCE_BYTES + 16 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone)]
struct Access {
    key: Option<Arc<str>>,
    operations: Arc<Semaphore>,
}

pub(super) fn routes(key: Option<Arc<str>>) -> Router<App> {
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
                        .layer(DefaultBodyLimit::max(BODY_BYTES))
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
    let key = access.key.as_deref().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Voice management requires VOX_API_KEY",
        )
    })?;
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
    language: &'static str,
    gender: Option<&'static str>,
    description: Option<&'static str>,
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
            gender: None,
            description: None,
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
        .tts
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
    language: &'static str,
    gender: Option<&'static str>,
    is_cloned: bool,
    created_at: i64,
}

async fn create(
    State(app): State<App>,
    form: Result<Multipart, MultipartRejection>,
) -> Result<Json<CreatedVoice>, ApiError> {
    let store = store(&app)?;
    let form = form.map_err(|_| ApiError::invalid("Expected multipart/form-data"))?;
    let voice = timeout(REQUEST_TIMEOUT, read_registration(form))
        .await
        .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "Voice upload timed out"))??;
    let crate::voices::Registration { voice, created_at } =
        store.register(voice.name, voice.wav).await?;
    Ok(Json(CreatedVoice {
        id: voice.id,
        name: voice.name,
        language: voice.language,
        gender: None,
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

struct Registration {
    name: String,
    wav: Vec<u8>,
}

async fn read_registration(mut form: Multipart) -> Result<Registration, ApiError> {
    let mut name = None;
    let mut wav = None;
    let mut consent = false;
    while let Some(mut field) = form.next_field().await.map_err(multipart_error)? {
        let limit = match field.name() {
            Some("audio_sample") if wav.is_none() => MAX_REFERENCE_BYTES,
            Some("name") if name.is_none() => FIELD_BYTES,
            Some("consent_attested") if !consent => FIELD_BYTES,
            _ => {
                return Err(ApiError::invalid(
                    "Unsupported or duplicate voice upload field",
                ))
            }
        };
        let mut bytes = Vec::new();
        while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
            if bytes.len().saturating_add(chunk.len()) > limit {
                return Err(ApiError::too_large());
            }
            bytes.extend_from_slice(&chunk);
        }
        match field.name() {
            Some("audio_sample") => wav = Some(bytes),
            Some("name") => {
                name = Some(
                    String::from_utf8(bytes)
                        .map_err(|_| ApiError::invalid("Voice name must be UTF-8"))?,
                )
            }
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
    Ok(Registration {
        name: name.ok_or_else(|| ApiError::invalid("Voice name is required"))?,
        wav: wav.ok_or_else(|| ApiError::invalid("An audio_sample WAV is required"))?,
    })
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
