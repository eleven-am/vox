mod models;
mod narration;
mod openapi;
mod output;
mod policy;
mod realtime;
mod recording_stream;
mod request_id;
mod transcription;
mod voices;

use std::{io, sync::Arc};

use axum::{
    extract::{DefaultBodyLimit, FromRequest, Request, State},
    http::{header, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use tokio::{sync::Semaphore, time::timeout};

use crate::{auth, speech, Vox};
use output::Format;
pub use policy::with_request_policy;

pub const DEFAULT_UPLOAD_BYTES: usize = 512 * 1024 * 1024;
const MAX_UPLOAD_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const SPEECH_BODY_BYTES: usize = 8 * 1024 * 1024;
const MAX_SPEECH_RESPONSES: usize = 4;
const RESPONSE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

#[derive(Clone)]
struct App {
    vox: Arc<Vox>,
    uploads: transcription::Uploads,
    speech_responses: Arc<Semaphore>,
}

pub fn router(vox: Arc<Vox>, key: Option<String>, upload_bytes: usize) -> io::Result<Router> {
    if upload_bytes == 0 || upload_bytes as u64 > MAX_UPLOAD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid VOX_MAX_UPLOAD_BYTES",
        ));
    }
    let key = key.and_then(|key| (!key.trim().is_empty()).then(|| Arc::<str>::from(key.trim())));
    if key.is_none() && vox.tts.voice_store().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Voice storage requires a configured API key",
        ));
    }
    let app = App {
        vox,
        uploads: transcription::Uploads::new(upload_bytes),
        speech_responses: Arc::new(Semaphore::new(MAX_SPEECH_RESPONSES)),
    };
    Ok(routes(app.uploads.body_limit())
        .layer(middleware::from_fn_with_state(key.clone(), authenticate))
        .merge(voices::routes(key, app.uploads.byte_limit()))
        .merge(probes())
        .fallback(route_not_found)
        .method_not_allowed_fallback(method_not_allowed)
        .with_state(app))
}

async fn route_not_found() -> ApiError {
    ApiError::new(StatusCode::NOT_FOUND, "Not Found")
}

async fn method_not_allowed() -> ApiError {
    ApiError::new(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed")
}

fn probes() -> Router<App> {
    Router::new()
        .route("/health", get(health))
        .route("/healthz", get(health))
        .route("/v1/health", get(health))
        .route("/readyz", get(readiness))
}

async fn health() -> Json<super::system::Health> {
    Json(super::system::health())
}

async fn readiness(State(app): State<App>) -> impl IntoResponse {
    let readiness =
        super::system::Readiness::from_engines(app.vox.stt.is_ready(), app.vox.kokoro().is_ready());
    let status = if readiness.unhealthy_models.is_empty() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(readiness))
}

fn routes(upload_body_limit: usize) -> Router<App> {
    Router::new()
        .merge(openapi::routes())
        .merge(models::routes())
        .route("/v1/audio/stream", get(realtime::upgrade))
        .route("/v1/audio/speech/stream", get(narration::upgrade))
        .route(
            "/v1/audio/transcriptions/stream",
            get(recording_stream::upgrade),
        )
        .route(
            "/v1/audio/transcriptions",
            post(transcription::transcribe).layer(DefaultBodyLimit::max(upload_body_limit)),
        )
        .route(
            "/v1/audio/speech",
            post(synthesize).layer(DefaultBodyLimit::max(SPEECH_BODY_BYTES)),
        )
}

async fn authenticate(
    State(key): State<Option<Arc<str>>>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    check_key(key.as_deref(), &request)?;
    Ok(next.run(request).await)
}

fn check_key(key: Option<&str>, request: &Request) -> Result<(), ApiError> {
    if !auth::allowed_http(key, request.headers(), request.uri()) {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "missing or invalid API key",
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SpeechVoice {
    Name(String),
    Custom(CustomVoice),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CustomVoice {
    id: String,
}

#[derive(Deserialize)]
struct SpeechBody {
    input: String,
    #[serde(default)]
    model: String,
    voice: Option<SpeechVoice>,
    speed: Option<f32>,
    language: Option<String>,
    response_format: Option<String>,
    stream_format: Option<String>,
    #[serde(rename = "stream")]
    _stream: Option<bool>,
    #[serde(default)]
    params: serde_json::Map<String, serde_json::Value>,
}

impl SpeechBody {
    fn into_request(self) -> Result<(speech::SpeechRequest, Format), ApiError> {
        if !matches!(self.stream_format.as_deref(), None | Some("audio")) {
            return Err(ApiError::invalid(
                "Only the audio stream format is supported",
            ));
        }
        let format = Format::parse(self.response_format.as_deref())?;
        let generation = crate::synthesis::generation_params(self.params)
            .map_err(|error| ApiError::from(speech::Error::from(error)))?;
        let voice = match self.voice {
            None => String::new(),
            Some(SpeechVoice::Name(name)) => name,
            Some(SpeechVoice::Custom(voice)) if crate::voices::valid_id(&voice.id) => voice.id,
            Some(SpeechVoice::Custom(_)) => {
                return Err(ApiError::invalid("Invalid custom voice ID"))
            }
        };
        Ok((
            speech::SpeechRequest {
                input: self.input,
                model: self.model,
                voice,
                speed: speech::synthesis_speed(self.speed.unwrap_or_default()),
                language: self.language.unwrap_or_default(),
                generation,
            },
            format,
        ))
    }
}

async fn synthesize(State(app): State<App>, request: Request) -> Result<Response, ApiError> {
    let permit = timeout(
        RESPONSE_TIMEOUT,
        app.speech_responses.clone().acquire_owned(),
    )
    .await
    .map_err(|_| speech::Error::Busy)?
    .map_err(|_| speech::Error::Busy)?;
    let Json(body) = timeout(
        RESPONSE_TIMEOUT,
        Json::<SpeechBody>::from_request(request, &app),
    )
    .await
    .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "Speech request timed out"))?
    .map_err(|error| {
        if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError::too_large()
        } else {
            ApiError::invalid("Invalid speech JSON")
        }
    })?;
    let (request, format) = body.into_request()?;
    let synthesis = app.vox.generate_speech(request).await?;
    let body = timeout(RESPONSE_TIMEOUT, output::encode(synthesis, format, permit))
        .await
        .map_err(|_| ApiError::new(StatusCode::GATEWAY_TIMEOUT, "Speech response timed out"))??;
    Ok((
        [
            (header::CONTENT_TYPE, format.content_type()),
            (header::CONTENT_DISPOSITION, format.content_disposition()),
        ],
        body,
    )
        .into_response())
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: &'static str,
}

impl ApiError {
    fn new(status: StatusCode, message: &'static str) -> Self {
        Self { status, message }
    }

    fn invalid(message: &'static str) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    fn too_large() -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request exceeds the configured byte limit",
        )
    }
}

impl From<speech::Error> for ApiError {
    fn from(error: speech::Error) -> Self {
        match error {
            speech::Error::Invalid(reason) => Self::invalid(reason),
            speech::Error::ModelSelection(error) => error.into(),
            speech::Error::Busy => Self::new(
                StatusCode::TOO_MANY_REQUESTS,
                "Speech capacity stayed full; retry later",
            ),
            speech::Error::Unavailable => {
                Self::new(StatusCode::SERVICE_UNAVAILABLE, "Speech engine unavailable")
            }
            speech::Error::Internal => {
                Self::new(StatusCode::INTERNAL_SERVER_ERROR, "Speech request failed")
            }
        }
    }
}

impl From<crate::models::SelectionError> for ApiError {
    fn from(error: crate::models::SelectionError) -> Self {
        use crate::models::SelectionError;
        match error {
            SelectionError::Missing => Self::new(StatusCode::NOT_FOUND, error.message()),
            SelectionError::WrongKind(_) => Self::invalid(error.message()),
        }
    }
}

#[derive(Serialize)]
struct ErrorBody {
    detail: &'static str,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (
            self.status,
            Json(ErrorBody {
                detail: self.message,
            }),
        )
            .into_response();
        if self.status == StatusCode::UNAUTHORIZED {
            response
                .headers_mut()
                .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        }
        response
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_has_openai_defaults_and_explicit_format_rejection() {
        let body: SpeechBody = serde_json::from_str(r#"{"input":"Hello."}"#).unwrap();
        let (request, format) = body.into_request().unwrap();
        assert_eq!(request.input, "Hello.");
        assert_eq!(request.speed, 1.0);
        assert_eq!(format.content_type(), "audio/wav");
        assert_eq!(
            format.content_disposition(),
            "attachment; filename=speech.wav"
        );

        let body: SpeechBody =
            serde_json::from_str(r#"{"input":"Hello.","response_format":"wav","stream":true}"#)
                .unwrap();
        let (_, format) = body.into_request().unwrap();
        assert_eq!(format.content_type(), "audio/wav");

        for options in [
            r#"{"input":"Hello.","stream_format":"sse"}"#,
            r#"{"input":"Hello.","response_format":"unknown"}"#,
            r#"{"input":"Hello.","params":{"unsupported":true}}"#,
        ] {
            let body: SpeechBody = serde_json::from_str(options).unwrap();
            assert!(body.into_request().is_err());
        }
        let body: SpeechBody =
            serde_json::from_str(r#"{"input":"Hello.","instructions":"whisper","user":"u1"}"#)
                .unwrap();
        assert_eq!(body.into_request().unwrap().0.input, "Hello.");
    }

    #[test]
    fn speech_speed_is_clamped_to_the_engine_range_like_python() {
        for (speed, expected) in [(0.25, 0.5), (4.0, 2.0), (1.25, 1.25), (0.0, 1.0)] {
            let body: SpeechBody =
                serde_json::from_value(serde_json::json!({"input": "Hello.", "speed": speed}))
                    .unwrap();
            assert_eq!(body.into_request().unwrap().0.speed, expected);
        }
    }

    #[test]
    fn speech_accepts_custom_ids_and_does_not_treat_preset_objects_as_voice_ids() {
        let input = r#"{"input":"Hello.","model":"chatterbox-tts-turbo:0.1.7","voice":{"id":"voice_a123a123a123a123a123a123a123a123"}}"#;
        let body: SpeechBody = serde_json::from_str(input).unwrap();
        let (request, _) = body.into_request().unwrap();
        assert_eq!(request.voice, "voice_a123a123a123a123a123a123a123a123");
        let input = r#"{"input":"Hello.","voice":{"id":"af_heart"}}"#;
        assert!(serde_json::from_str::<SpeechBody>(input)
            .unwrap()
            .into_request()
            .is_err());
    }

    #[tokio::test]
    async fn unknown_routes_and_methods_answer_with_a_json_detail() {
        use axum::body::{to_bytes, Body};
        use axum::http::Request as HttpRequest;
        use tower::Service;

        let app = Router::new()
            .route("/audio", post(|| async { StatusCode::NO_CONTENT }))
            .fallback(route_not_found)
            .method_not_allowed_fallback(method_not_allowed);
        let mut service = app.into_service::<Body>();
        for (request, status, detail) in [
            (
                HttpRequest::get("/missing").body(Body::empty()).unwrap(),
                StatusCode::NOT_FOUND,
                "Not Found",
            ),
            (
                HttpRequest::get("/audio").body(Body::empty()).unwrap(),
                StatusCode::METHOD_NOT_ALLOWED,
                "Method Not Allowed",
            ),
        ] {
            let response = service.call(request).await.unwrap();
            assert_eq!(response.status(), status);
            let body = to_bytes(response.into_body(), 1024).await.unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body, serde_json::json!({ "detail": detail }));
        }
    }

    #[tokio::test]
    async fn authentication_rejects_before_the_route_reads_the_body() {
        use axum::body::{to_bytes, Body};
        use axum::http::Request as HttpRequest;
        use tower::Service;

        let app = Router::new()
            .route("/audio", post(|| async { StatusCode::NO_CONTENT }))
            .layer(middleware::from_fn_with_state(
                Some(Arc::<str>::from("example")),
                authenticate,
            ));
        let mut service = app.into_service::<Body>();
        let denied = service
            .call(HttpRequest::post("/audio").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
        let body = to_bytes(denied.into_body(), 1024).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"detail":"missing or invalid API key"})
        );
        let accepted = service
            .call(
                HttpRequest::post("/audio")
                    .header("authorization", "Bearer example")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(accepted.status(), StatusCode::NO_CONTENT);
        for (bearer, key, expected) in [
            ("", "", StatusCode::NO_CONTENT),
            ("Bearer incorrect", "example", StatusCode::UNAUTHORIZED),
            ("", "incorrect", StatusCode::UNAUTHORIZED),
        ] {
            let response = service
                .call(
                    HttpRequest::post("/audio?api_key=exam%70le")
                        .header("authorization", bearer)
                        .header("x-api-key", key)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), expected);
        }
    }
}
