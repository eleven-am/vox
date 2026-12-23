use std::{
    fs::File,
    time::{Duration, Instant},
};

use serde::Serialize;
use vox_tts::{GenerationParams, Synthesis};

use crate::{
    annotation::Annotation,
    models::{Kind, SelectionError},
    speech_context, Vox,
};

pub(crate) mod timestamps;

pub(crate) const PARAKEET_MODEL: &str = "parakeet-stt:tdt-0.6b-v3";
pub(crate) const LIVE_METADATA_BUDGET: Duration = Duration::from_millis(750);
const MAX_TRANSCRIPT_BYTES: usize = 16 * 1024 * 1024;
const MAX_TRANSCRIPT_SEGMENTS: usize = 16_384;
const TIMED_WORD_BUDGET_BYTES: usize = 96;

/// Returns the speaking rate to synthesize with.
///
/// A missing or non-positive speed means the normal rate; any other value is
/// clamped to the 0.5–2.0 range the engines support, as Python Vox does.
pub(crate) fn synthesis_speed(speed: f32) -> f32 {
    if speed > 0.0 {
        speed.clamp(0.5, 2.0)
    } else {
        1.0
    }
}

#[derive(Debug)]
pub(crate) enum Error {
    Invalid(&'static str),
    ModelSelection(SelectionError),
    Busy,
    Unavailable,
    Internal,
}

impl Error {
    pub fn message(&self) -> &'static str {
        match self {
            Self::Invalid(reason) => reason,
            Self::ModelSelection(error) => error.message(),
            Self::Busy => "Speech capacity is full",
            Self::Unavailable => "Speech engine unavailable",
            Self::Internal => "Speech request failed",
        }
    }
}

pub(crate) struct RecordingRequest {
    pub file: File,
    pub model: String,
    pub speech_context: bool,
    pub word_timestamps: bool,
    pub language: Option<String>,
    pub temperature: f32,
    pub format: Option<vox_stt::RecordingFormat>,
}

#[derive(Serialize)]
pub(crate) struct Transcript {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech_context: Option<serde_json::Value>,
}

pub(crate) struct DetailedTranscript {
    pub text: String,
    pub language: Option<String>,
    pub duration_samples: u64,
    pub processing_ms: i32,
    pub segments: Vec<vox_stt::TranscriptSegment>,
    pub speech_context: Option<speech_context::Context>,
}

#[derive(Default)]
pub(crate) struct LiveMetadata {
    pub annotation: Annotation,
    pub context: Option<prost_types::Struct>,
}

impl LiveMetadata {
    pub(crate) fn unavailable(capture_context: bool) -> Self {
        Self {
            context: capture_context.then(|| speech_context::Context::failed().into_wire()),
            ..Self::default()
        }
    }
}

pub(crate) struct SpeechRequest {
    pub input: String,
    pub model: String,
    pub voice: String,
    pub speed: f32,
    pub language: String,
    pub generation: GenerationParams,
}

pub(crate) struct TranscriptParts {
    include_segments: bool,
    word_timestamps: bool,
    pub(crate) text: String,
    pub(crate) segments: Vec<vox_stt::TranscriptSegment>,
    words: usize,
    exceeded: bool,
}

impl TranscriptParts {
    pub(crate) fn new(include_segments: bool, word_timestamps: bool) -> Self {
        Self {
            include_segments: include_segments || word_timestamps,
            word_timestamps,
            text: String::new(),
            segments: Vec::new(),
            words: 0,
            exceeded: false,
        }
    }

    pub(crate) fn push(&mut self, segment: vox_stt::TranscriptSegment) -> vox_stt::Result<()> {
        let part = segment.text.trim();
        if part.is_empty() {
            return Ok(());
        }
        self.words = self.words.saturating_add(segment.words.len());
        let text_copies = 1 + self.include_segments as usize + self.word_timestamps as usize;
        let text_bytes = (self.text.len() + part.len() + 1).saturating_mul(text_copies);
        let estimate = self
            .words
            .saturating_mul(TIMED_WORD_BUDGET_BYTES)
            .saturating_add(text_bytes);
        if estimate > MAX_TRANSCRIPT_BYTES
            || (self.include_segments && self.segments.len() >= MAX_TRANSCRIPT_SEGMENTS)
        {
            self.exceeded = true;
            return Err(vox_stt::Error::Cancelled);
        }
        if !self.text.is_empty() {
            self.text.push(' ');
        }
        self.text.push_str(part);
        if self.include_segments {
            self.segments.push(segment);
        }
        Ok(())
    }

    pub(crate) fn check<T>(&self, result: vox_stt::Result<T>) -> Result<T, Error> {
        if self.exceeded {
            return Err(Error::Invalid("Transcription exceeds the response limit"));
        }
        result.map_err(Error::from)
    }
}

impl Vox {
    pub(crate) async fn live_metadata(
        &self,
        text: &str,
        language: &str,
        mut pending: Option<speech_context::Pending>,
        capture_context: bool,
        deadline: tokio::time::Instant,
    ) -> LiveMetadata {
        let context = async {
            match pending.as_mut() {
                Some(pending) => Some(
                    speech_context::Pending::ready(Some(pending))
                        .await
                        .into_wire(),
                ),
                None => LiveMetadata::unavailable(capture_context).context,
            }
        };
        let annotation = async {
            match self.annotation.as_ref() {
                Some(analyzer) => analyzer.annotate_live(text, language, deadline).await,
                None => Annotation::default(),
            }
        };
        let (context, annotation) = tokio::join!(context, annotation);
        LiveMetadata {
            annotation,
            context,
        }
    }

    pub(crate) fn validate_recognition(&self, model: &str, temperature: f32) -> Result<(), Error> {
        self.select_requested_model(model, Kind::Stt)
            .map_err(Error::ModelSelection)?;
        if !temperature.is_finite() {
            return Err(Error::Invalid("Invalid transcription temperature"));
        }
        Ok(())
    }

    pub(crate) async fn annotate_text(
        &self,
        text: &str,
        language: &str,
    ) -> Result<Annotation, Error> {
        if text.trim().is_empty() {
            return Ok(Annotation::default());
        }
        self.annotation
            .as_ref()
            .ok_or(Error::Unavailable)?
            .annotate(text, language)
            .await
    }

    pub(crate) async fn annotate_recording(&self, transcript: &DetailedTranscript) -> Annotation {
        self.annotate_text(
            &transcript.text,
            transcript.language.as_deref().unwrap_or("en"),
        )
        .await
        .unwrap_or_default()
    }

    pub(crate) async fn transcribe(
        &self,
        request: RecordingRequest,
        include_segments: bool,
    ) -> Result<DetailedTranscript, Error> {
        self.validate_recognition(&request.model, request.temperature)?;
        let mut parts = TranscriptParts::new(include_segments, request.word_timestamps);
        let start = Instant::now();
        let result = self
            .stt
            .transcribe_recording_with_options(
                request.file,
                vox_stt::RecordingOptions {
                    capture_context: request.speech_context && self.speech_context.is_some(),
                    word_timestamps: request.word_timestamps,
                    format: request.format,
                },
                |segment| parts.push(segment),
            )
            .await;
        let summary = parts.check(result)?;
        Ok(self
            .finish_recording(
                parts,
                summary,
                request.language,
                request.speech_context,
                start.elapsed(),
            )
            .await)
    }

    pub(crate) async fn finish_recording(
        &self,
        parts: TranscriptParts,
        summary: vox_stt::RecordingSummary,
        language: Option<String>,
        speech_context: bool,
        elapsed: std::time::Duration,
    ) -> DetailedTranscript {
        let context = if speech_context {
            Some(match &self.speech_context {
                Some(analyzer) => analyzer.analyze_recording(summary.context_audio).await,
                None => speech_context::Context::failed(),
            })
        } else {
            None
        };
        DetailedTranscript {
            text: parts.text,
            language,
            duration_samples: summary.duration_samples,
            processing_ms: i32::try_from(elapsed.as_millis()).unwrap_or(i32::MAX),
            segments: parts.segments,
            speech_context: context,
        }
    }

    pub(crate) async fn generate_speech(&self, req: SpeechRequest) -> Result<Synthesis, Error> {
        if req.input.trim().is_empty() {
            return Err(Error::Invalid("Speech input must be nonempty"));
        }
        let model = self
            .select_requested_model(&req.model, Kind::Tts)
            .map_err(Error::ModelSelection)?;
        self.tts
            .from_article(
                model,
                &req.voice,
                &req.language,
                req.speed,
                req.generation,
                req.input,
            )
            .await
            .map_err(Error::from)
    }
}

impl DetailedTranscript {
    pub(crate) fn take_speech_context_json(&mut self) -> Option<serde_json::Value> {
        self.speech_context
            .take()
            .map(|context| crate::grpc::struct_json(context.into_wire()))
    }

    pub(crate) fn into_plain_json(mut self) -> Transcript {
        let speech_context = self.take_speech_context_json();
        Transcript {
            text: self.text,
            speech_context,
        }
    }
}

pub(crate) fn sample_milliseconds(samples: u64) -> i32 {
    i32::try_from(samples.saturating_mul(1000) / u64::from(vox_stt::SAMPLE_RATE))
        .unwrap_or(i32::MAX)
}

impl From<vox_stt::Error> for Error {
    fn from(error: vox_stt::Error) -> Self {
        match error {
            vox_stt::Error::InvalidAudio(reason) => Self::Invalid(reason),
            vox_stt::Error::Rejected(_) => {
                Self::Invalid("The speech engine could not decode this audio")
            }
            vox_stt::Error::RecordingDecode(error)
                if error.kind() == std::io::ErrorKind::InvalidData =>
            {
                Self::Invalid("Unable to decode the uploaded audio")
            }
            vox_stt::Error::Busy => Self::Busy,
            vox_stt::Error::Closed
            | vox_stt::Error::Model(_)
            | vox_stt::Error::WorkerInterrupted(_) => Self::Unavailable,
            _ => Self::Internal,
        }
    }
}

impl From<vox_tts::Error> for Error {
    fn from(error: vox_tts::Error) -> Self {
        match error {
            vox_tts::Error::Invalid(reason) | vox_tts::Error::Unsupported(reason) => {
                Self::Invalid(reason)
            }
            vox_tts::Error::Rejected(_) => {
                Self::Invalid("The speech engine could not render this text")
            }
            vox_tts::Error::Busy => Self::Busy,
            vox_tts::Error::Closed
            | vox_tts::Error::WorkerInterrupted(_)
            | vox_tts::Error::WorkerUnavailable(_)
            | vox_tts::Error::Model(_) => Self::Unavailable,
            vox_tts::Error::Cancelled => Self::Internal,
        }
    }
}
