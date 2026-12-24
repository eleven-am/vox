//! `POST /v1/audio/speech`: OpenAI-style speech synthesis returning one
//! encoded audio body.

use std::time::Duration;

use axum::{
    extract::{FromRequest, Request, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use tokio::time::timeout;

use super::{output, output::Format, ApiError, App};
use crate::speech;

/// Largest accepted speech request body.
pub(super) const BODY_BYTES: usize = 8 * 1024 * 1024;
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(300);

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

/// Synthesizes the request's text and answers with audio in its
/// `response_format`, waiting up to five minutes for a response slot, the
/// request body and the encoded audio.
pub(super) async fn synthesize(
    State(app): State<App>,
    request: Request,
) -> Result<Response, ApiError> {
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
}
