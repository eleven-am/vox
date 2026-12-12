mod output;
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
        .merge(voices::routes(key))
        .route("/v1/health", get(readiness))
        .with_state(app))
}

async fn readiness(State(app): State<App>) -> StatusCode {
    readiness_status(
        app.vox.stt.is_ready(),
        app.vox.kokoro().load().gpu.available,
    )
}

fn readiness_status(recognition: bool, default_synthesis: bool) -> StatusCode {
    if recognition && default_synthesis {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}
fn routes(upload_body_limit: usize) -> Router<App> {
    Router::new()
        .route("/v1/models", get(list_models))
        .route(
            "/v1/audio/transcriptions",
            post(transcription::transcribe).layer(DefaultBodyLimit::max(upload_body_limit)),
        )
        .route(
            "/v1/audio/speech",
            post(synthesize).layer(DefaultBodyLimit::max(SPEECH_BODY_BYTES)),
        )
}

#[derive(Serialize)]
struct Models {
    models: Vec<ModelEntry>,
}

#[derive(Serialize)]
struct ModelEntry {
    name: &'static str,
    #[serde(rename = "type")]
    kind: &'static str,
    format: &'static str,
    architecture: &'static str,
    size_bytes: u64,
    description: &'static str,
}

async fn list_models(State(app): State<App>) -> Json<Models> {
    let models = std::iter::once(ModelEntry {
        name: speech::PARAKEET_MODEL,
        kind: "stt",
        format: "onnx",
        architecture: "parakeet-tdt",
        size_bytes: 0,
        description: "CUDA transcription",
    })
    .chain(app.vox.tts.configured_models().map(|model| ModelEntry {
        name: model.model,
        kind: "tts",
        format: "onnx",
        architecture: model.model.split(':').next().unwrap(),
        size_bytes: 0,
        description: if model.reference_voice {
            "CUDA synthesis with reference voices"
        } else {
            "CUDA synthesis with preset voices"
        },
    }))
    .collect();
    Json(Models { models })
}

async fn authenticate(
    State(key): State<Option<Arc<str>>>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    check_key(key.as_deref(), request.headers())?;
    Ok(next.run(request).await)
}

fn check_key(key: Option<&str>, headers: &axum::http::HeaderMap) -> Result<(), ApiError> {
    let authorization = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok());
    let api_key = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok());
    if !auth::allowed(key, authorization, api_key) {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "Missing or invalid API key",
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
#[serde(deny_unknown_fields)]
struct SpeechBody {
    input: String,
    #[serde(default)]
    model: String,
    voice: Option<SpeechVoice>,
    speed: Option<f32>,
    language: Option<String>,
    response_format: Option<String>,
    stream_format: Option<String>,
    stream: Option<bool>,
}

impl SpeechBody {
    fn into_request(self) -> Result<(speech::SpeechRequest, Format, bool), ApiError> {
        if !matches!(self.stream_format.as_deref(), None | Some("audio")) {
            return Err(ApiError::invalid(
                "Only the audio stream format is supported",
            ));
        }
        let format = Format::parse(self.response_format.as_deref())?;
        let stream = self.stream.unwrap_or(true) && format != Format::Wav;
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
                speed: self.speed.unwrap_or(1.0),
                language: self.language.unwrap_or_default(),
            },
            format,
            stream,
        ))
    }
}

async fn synthesize(State(app): State<App>, request: Request) -> Result<Response, ApiError> {
    let permit = app
        .speech_responses
        .clone()
        .try_acquire_owned()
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
            ApiError::invalid("Invalid speech JSON or unsupported field")
        }
    })?;
    let (request, format, stream) = body.into_request()?;
    let synthesis = app.vox.generate_speech(request).await?;
    let body = timeout(
        RESPONSE_TIMEOUT,
        output::encode(synthesis, format, stream, permit),
    )
    .await
    .map_err(|_| ApiError::new(StatusCode::GATEWAY_TIMEOUT, "Speech response timed out"))??;
    Ok(([(header::CONTENT_TYPE, format.content_type())], body).into_response())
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
            speech::Error::Busy => {
                Self::new(StatusCode::TOO_MANY_REQUESTS, "Speech capacity is full")
            }
            speech::Error::Unavailable => {
                Self::new(StatusCode::SERVICE_UNAVAILABLE, "Speech engine unavailable")
            }
            speech::Error::Internal => {
                Self::new(StatusCode::INTERNAL_SERVER_ERROR, "Speech request failed")
            }
        }
    }
}

#[derive(Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    message: &'static str,
    #[serde(rename = "type")]
    kind: &'static str,
    param: Option<&'static str>,
    code: Option<&'static str>,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = match self.status {
            StatusCode::UNAUTHORIZED => "authentication_error",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            status if status.is_server_error() => "server_error",
            _ => "invalid_request_error",
        };
        let detail = ErrorDetail {
            message: self.message,
            kind,
            param: None,
            code: None,
        };
        let mut response = (self.status, Json(ErrorBody { error: detail })).into_response();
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
    fn readiness_requires_both_default_engines() {
        assert_eq!(readiness_status(true, true), StatusCode::OK);
        assert_eq!(
            readiness_status(false, true),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            readiness_status(true, false),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn speech_has_openai_defaults_and_explicit_format_rejection() {
        let body: SpeechBody = serde_json::from_str(r#"{"input":"Hello."}"#).unwrap();
        let (request, format, stream) = body.into_request().unwrap();
        assert_eq!(request.input, "Hello.");
        assert_eq!(request.speed, 1.0);
        assert_eq!(format.content_type(), "audio/mpeg");
        assert!(stream);

        let body: SpeechBody =
            serde_json::from_str(r#"{"input":"Hello.","response_format":"wav","stream":true}"#)
                .unwrap();
        let (_, format, stream) = body.into_request().unwrap();
        assert_eq!(format.content_type(), "audio/wav");
        assert!(!stream);

        for options in [
            r#"{"input":"Hello.","stream_format":"sse"}"#,
            r#"{"input":"Hello.","response_format":"flac"}"#,
        ] {
            let body: SpeechBody = serde_json::from_str(options).unwrap();
            assert!(body.into_request().is_err());
        }
        assert!(serde_json::from_str::<SpeechBody>(
            r#"{"input":"Hello.","instructions":"whisper"}"#
        )
        .is_err());
    }

    #[test]
    fn speech_accepts_custom_ids_and_does_not_treat_preset_objects_as_voice_ids() {
        let input = r#"{"input":"Hello.","model":"chatterbox-tts-turbo:0.1.7","voice":{"id":"voice_a123a123a123a123a123a123a123a123"}}"#;
        let body: SpeechBody = serde_json::from_str(input).unwrap();
        let (request, _, _) = body.into_request().unwrap();
        assert_eq!(request.voice, "voice_a123a123a123a123a123a123a123a123");
        let input = r#"{"input":"Hello.","voice":{"id":"af_heart"}}"#;
        assert!(serde_json::from_str::<SpeechBody>(input)
            .unwrap()
            .into_request()
            .is_err());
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
        assert_eq!(body["error"]["type"], "authentication_error");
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
    }
}
