use std::{sync::Arc, time::Duration};

use axum::{
    extract::{
        multipart::MultipartRejection, DefaultBodyLimit, Multipart, Path, Query, Request, State,
    },
    http::StatusCode,
    middleware::{self, Next},
    response::Response,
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
            delete(remove).layer(middleware::from_fn_with_state(access, authorize)),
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
    check_key(Some(key), request.headers())?;
    let _operation = access.operations.try_acquire().map_err(|_| {
        ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "Voice management capacity is full",
        )
    })?;
    Ok(next.run(request).await)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListQuery {
    model: Option<String>,
}

#[derive(Serialize)]
struct ListedVoices {
    voices: Vec<Metadata>,
}

async fn list(
    State(app): State<App>,
    query: Result<Query<ListQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<Json<ListedVoices>, ApiError> {
    let Query(query) = query.map_err(|_| ApiError::invalid("Invalid voice query"))?;
    let voices = app
        .vox
        .tts
        .list_voices(query.model.as_deref().filter(|model| !model.is_empty()))
        .await?;
    Ok(Json(ListedVoices { voices }))
}

async fn create(
    State(app): State<App>,
    form: Result<Multipart, MultipartRejection>,
) -> Result<(StatusCode, Json<Metadata>), ApiError> {
    let store = store(&app)?;
    let form = form.map_err(|_| ApiError::invalid("Expected multipart/form-data"))?;
    let voice = timeout(REQUEST_TIMEOUT, read_registration(form))
        .await
        .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "Voice upload timed out"))??;
    Ok((
        StatusCode::CREATED,
        Json(store.register(voice.name, voice.wav).await?),
    ))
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
