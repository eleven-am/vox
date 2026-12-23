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
use crate::annotation::{Annotation, Entity};
use crate::speech::{
    sample_milliseconds, DetailedTranscript, Error, RecordingRequest, PARAKEET_MODEL,
};
use serde::Serialize;

const SMALL_FIELD_BYTES: usize = 1024;
const MULTIPART_OVERHEAD_BYTES: usize = 64 * 1024;
const MAX_UPLOADS: usize = 2;
const UPLOAD_TIMEOUT: Duration = Duration::from_secs(300);
const KNOWN_FIELDS: &[&str] = &[
    "file",
    "model",
    "response_format",
    "language",
    "timestamp_granularities",
    "timestamp_granularities[]",
    "speech_context",
    "temperature",
    "stream",
];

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
        self.byte_limit() + MULTIPART_OVERHEAD_BYTES
    }

    pub(super) fn byte_limit(&self) -> usize {
        self.bytes
    }
}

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

struct AudioUpload {
    recording: RecordingRequest,
    format: AudioFormat,
}

enum AudioFormat {
    Json,
    Text,
    Verbose(TimestampGranularities),
}

impl AudioFormat {
    fn includes_segments(&self) -> bool {
        matches!(self, Self::Verbose(timestamps) if timestamps.segments)
    }

    fn respond(self, transcript: DetailedTranscript, annotation: Annotation) -> Response {
        match self {
            Self::Json => Json(transcript.into_plain_json()).into_response(),
            Self::Text => transcript.text.into_response(),
            Self::Verbose(timestamps) => {
                let mut transcript = transcript;
                let speech_context = transcript.take_speech_context_json();
                Json(VerboseTranscript::from_recording(
                    &transcript,
                    timestamps,
                    speech_context,
                    annotation,
                ))
                .into_response()
            }
        }
    }
}

#[derive(Default)]
struct TimestampGranularities {
    specified: bool,
    segments: bool,
    words: bool,
}

impl TimestampGranularities {
    fn add(&mut self, value: &str) {
        let value = value.trim();
        if value.starts_with('[') {
            if let Ok(values) = serde_json::from_str::<Vec<serde_json::Value>>(value) {
                for item in &values {
                    self.add_name(item.as_str().unwrap_or("unknown"));
                }
                return;
            }
        }
        for name in value.split(',') {
            self.add_name(name);
        }
    }

    fn add_name(&mut self, name: &str) {
        let name = name.trim();
        self.specified |= !name.is_empty();
        self.segments |= name.eq_ignore_ascii_case("segment");
        self.words |= name.eq_ignore_ascii_case("word");
    }

    fn with_default(mut self) -> Self {
        self.segments |= !self.specified;
        self
    }
}

#[derive(Serialize)]
struct VerboseTranscript<'a> {
    model: &'static str,
    text: &'a str,
    language: Option<&'a str>,
    duration: f64,
    processing_ms: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<Vec<VerboseSegment<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<Vec<VerboseWord<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speech_context: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    entities: Vec<Entity>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    topics: Vec<String>,
}

impl<'a> VerboseTranscript<'a> {
    fn from_recording(
        transcript: &'a DetailedTranscript,
        timestamps: TimestampGranularities,
        speech_context: Option<serde_json::Value>,
        annotation: Annotation,
    ) -> Self {
        let segments = timestamps.segments.then(|| {
            transcript
                .segments
                .iter()
                .enumerate()
                .map(|(id, segment)| VerboseSegment {
                    id,
                    seek: sample_milliseconds(segment.start_sample),
                    start: sample_seconds(segment.start_sample),
                    end: sample_seconds(segment.end_sample),
                    text: &segment.text,
                    tokens: [],
                    temperature: 0.0,
                    avg_logprob: 0.0,
                    compression_ratio: 0.0,
                    no_speech_prob: 0.0,
                })
                .collect()
        });
        let words = timestamps.words.then(|| {
            transcript
                .segments
                .iter()
                .flat_map(|segment| &segment.words)
                .map(|word| VerboseWord {
                    word: &word.text,
                    start: sample_seconds(word.start_sample),
                    end: sample_seconds(word.end_sample),
                })
                .collect()
        });
        Self {
            model: PARAKEET_MODEL,
            text: &transcript.text,
            language: transcript.language.as_deref(),
            duration: sample_seconds(transcript.duration_samples),
            processing_ms: transcript.processing_ms,
            speech_context,
            segments,
            words,
            entities: annotation.entities,
            topics: annotation.topics,
        }
    }
}

#[derive(Serialize)]
struct VerboseSegment<'a> {
    id: usize,
    seek: i32,
    start: f64,
    end: f64,
    text: &'a str,
    tokens: [i32; 0],
    temperature: f32,
    avg_logprob: f32,
    compression_ratio: f32,
    no_speech_prob: f32,
}

#[derive(Serialize)]
struct VerboseWord<'a> {
    word: &'a str,
    start: f64,
    end: f64,
}

fn sample_seconds(samples: u64) -> f64 {
    f64::from(sample_milliseconds(samples)) / 1000.0
}

async fn read_upload(mut form: Multipart, limit: usize) -> Result<AudioUpload, ApiError> {
    let mut file = None;
    let mut model = None;
    let mut format = None;
    let mut language = None;
    let mut timestamps = TimestampGranularities::default();
    let mut speech_context = None;
    let mut temperature = None;
    let mut stream = None;
    while let Some(field) = form.next_field().await.map_err(multipart_error)? {
        match field.name() {
            Some("file") if file.is_none() => file = Some(spool(field, limit).await?),
            Some("model") if model.is_none() => model = Some(small_text(field).await?),
            Some("response_format") if format.is_none() => format = Some(small_text(field).await?),
            Some("language") if language.is_none() => language = Some(small_text(field).await?),
            Some("timestamp_granularities" | "timestamp_granularities[]") => {
                timestamps.add(&small_text(field).await?)
            }
            Some("speech_context") if speech_context.is_none() => {
                speech_context = Some(form_boolean(&small_text(field).await?)?);
            }
            Some("temperature") if temperature.is_none() => {
                let value = small_text(field)
                    .await?
                    .parse::<f32>()
                    .map_err(|_| ApiError::invalid("Invalid transcription temperature"))?;
                temperature = Some(value);
            }
            Some("stream") if stream.is_none() => {
                stream = Some(small_text(field).await?);
                if form_boolean(stream.as_deref().unwrap_or_default())? {
                    return Err(ApiError::invalid(
                        "Transcription streaming is not supported on this endpoint",
                    ));
                }
            }
            Some(name) if KNOWN_FIELDS.contains(&name) => {
                return Err(ApiError::invalid("Duplicate transcription field"))
            }
            _ => (),
        }
    }
    let file = file.ok_or_else(|| ApiError::invalid("An audio file is required"))?;
    let format = match format.as_deref() {
        None | Some("json") => AudioFormat::Json,
        Some("text") => AudioFormat::Text,
        Some("verbose_json") => AudioFormat::Verbose(timestamps.with_default()),
        _ => {
            return Err(ApiError::invalid(
                "Supported transcription formats are json, text, and verbose_json",
            ))
        }
    };
    let speech_context = speech_context.unwrap_or(false);
    if matches!(format, AudioFormat::Text) && speech_context {
        return Err(ApiError::invalid(
            "speech_context requires a structured JSON response format",
        ));
    }
    Ok(AudioUpload {
        recording: RecordingRequest {
            file,
            model: model.unwrap_or_default(),
            speech_context,
            word_timestamps: matches!(&format, AudioFormat::Verbose(timestamps) if timestamps.words),
            language: language.filter(|value| !value.is_empty()),
            temperature: temperature.unwrap_or_default(),
            format: None,
        },
        format,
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
        assert!(matches!(upload.format, AudioFormat::Text));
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
    async fn openai_fields_this_engine_does_not_use_are_ignored_but_duplicates_are_not() {
        let parts = format!(
            "{FILE}--vox\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nVox\r\n\
            --vox\r\nContent-Disposition: form-data; name=\"include[]\"\r\n\r\nlogprobs\r\n\
            --vox\r\nContent-Disposition: form-data; name=\"chunking_strategy\"\r\n\r\nauto\r\n"
        );
        let upload = read_upload(multipart(&parts).await, 5).await.unwrap();
        assert!(matches!(upload.format, AudioFormat::Json));

        let model = "--vox\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nparakeet\r\n";
        let duplicate = format!("{FILE}{model}{model}");
        let error = read_upload(multipart(&duplicate).await, 5)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn verbose_transcription_accepts_repeated_and_array_timestamp_options() {
        let parts = format!(
            "{FILE}--vox\r\nContent-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nword\r\n\
            --vox\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n\
            --vox\r\nContent-Disposition: form-data; name=\"temperature\"\r\n\r\n0.3\r\n\
            --vox\r\nContent-Disposition: form-data; name=\"timestamp_granularities\"\r\n\r\n[\"segment\"]\r\n"
        );
        let upload = read_upload(multipart(&parts).await, 5).await.unwrap();
        assert!(upload.recording.word_timestamps);
        assert!(upload.format.includes_segments());
        assert_eq!(upload.recording.temperature, 0.3);
    }

    #[tokio::test]
    async fn verbose_defaults_to_segments_but_plain_json_does_not_request_timings() {
        let verbose = format!(
            "{FILE}--vox\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n"
        );
        let upload = read_upload(multipart(&verbose).await, 5).await.unwrap();
        assert!(upload.format.includes_segments());
        assert!(!upload.recording.word_timestamps);
        let json = format!(
            "{FILE}--vox\r\nContent-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nword\r\n"
        );
        let upload = read_upload(multipart(&json).await, 5).await.unwrap();
        assert!(matches!(upload.format, AudioFormat::Json));
        assert!(!upload.format.includes_segments());
        assert!(!upload.recording.word_timestamps);
    }

    #[test]
    fn verbose_result_uses_seconds_for_bounds_and_milliseconds_for_seek() {
        let recording = DetailedTranscript {
            text: "hello".into(),
            language: None,
            duration_samples: 40_000,
            processing_ms: 41,
            segments: vec![vox_stt::TranscriptSegment {
                text: "hello".into(),
                start_sample: 16_000,
                end_sample: 40_000,
                words: vec![vox_stt::TranscriptWord {
                    text: "hello".into(),
                    start_sample: 20_000,
                    end_sample: 24_000,
                }],
            }],
            speech_context: None,
        };
        let payload = serde_json::to_value(VerboseTranscript::from_recording(
            &recording,
            TimestampGranularities {
                specified: true,
                segments: true,
                words: true,
            },
            None,
            Annotation::default(),
        ))
        .unwrap();
        assert_eq!(payload["language"], serde_json::Value::Null);
        assert_eq!(payload["processing_ms"], 41);
        assert_eq!(payload["duration"], 2.5);
        assert_eq!(payload["segments"][0]["seek"], 1000);
        assert_eq!(payload["segments"][0]["start"], 1.0);
        assert_eq!(
            payload["words"],
            serde_json::json!([{"word":"hello","start":1.25,"end":1.5}])
        );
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
