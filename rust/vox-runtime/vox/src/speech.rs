use std::{fs::File, time::Instant};

use serde::Serialize;
use vox_tts::Synthesis;

use crate::{speech_context, Vox};

pub(crate) const PARAKEET_MODEL: &str = "parakeet-stt:tdt-0.6b-v3";
const MAX_TRANSCRIPT_BYTES: usize = 16 * 1024 * 1024;

pub(crate) fn synthesis_speed(speed: f32) -> f32 {
    if speed > 0.0 {
        speed
    } else {
        1.0
    }
}

pub(crate) fn validate_recognition_temperature(temperature: f32) -> Result<(), Error> {
    if temperature != 0.0 {
        return Err(Error::Invalid("Parakeet supports only temperature=0"));
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) enum Error {
    Invalid(&'static str),
    Busy,
    Unavailable,
    Internal,
}

impl Error {
    pub fn message(&self) -> &'static str {
        match self {
            Self::Invalid(reason) => reason,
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
}

#[derive(Serialize)]
pub(crate) struct Transcript {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech_context: Option<serde_json::Value>,
}

pub(crate) struct DetailedTranscript {
    pub text: String,
    pub duration_samples: u64,
    pub processing_ms: i32,
    pub segments: Vec<vox_stt::TranscriptSegment>,
    pub speech_context: Option<speech_context::Context>,
}

pub(crate) struct SpeechRequest {
    pub input: String,
    pub model: String,
    pub voice: String,
    pub speed: f32,
    pub language: String,
}

impl Vox {
    pub(crate) async fn transcribe_audio(
        &self,
        request: RecordingRequest,
    ) -> Result<Transcript, Error> {
        let result = self.transcribe(request, false).await?;
        Ok(Transcript {
            text: result.text,
            speech_context: result
                .speech_context
                .map(|context| speech_context::wire_json(context.into_wire())),
        })
    }

    pub(crate) async fn transcribe(
        &self,
        request: RecordingRequest,
        include_segments: bool,
    ) -> Result<DetailedTranscript, Error> {
        if !matches!(
            crate::models::canonical_name(&request.model),
            "" | PARAKEET_MODEL
        ) {
            return Err(Error::Invalid("Unsupported transcription model"));
        }
        let mut text = String::new();
        let mut transcript_limit = false;
        let mut segments = Vec::new();
        let start = Instant::now();
        let result = self
            .stt
            .transcribe_recording(
                request.file,
                request.speech_context && self.speech_context.is_some(),
                |segment| {
                    let part = segment.text.trim();
                    if part.is_empty() {
                        return Ok(());
                    }
                    if text.len().saturating_add(part.len()).saturating_add(1)
                        > MAX_TRANSCRIPT_BYTES
                        || (include_segments && segments.len() >= 16_384)
                    {
                        transcript_limit = true;
                        return Err(vox_stt::Error::Cancelled);
                    }
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(part);
                    if include_segments {
                        segments.push(segment);
                    }
                    Ok(())
                },
            )
            .await;
        if transcript_limit {
            return Err(Error::Invalid("Transcription exceeds the response limit"));
        }
        let summary = result.map_err(Error::from)?;
        let context = if request.speech_context {
            Some(match &self.speech_context {
                Some(analyzer) => analyzer.analyze_recording(summary.context_audio).await,
                None => speech_context::Context::failed(),
            })
        } else {
            None
        };
        Ok(DetailedTranscript {
            text,
            duration_samples: summary.duration_samples,
            processing_ms: i32::try_from(start.elapsed().as_millis()).unwrap_or(i32::MAX),
            segments,
            speech_context: context,
        })
    }

    pub(crate) async fn generate_speech(&self, req: SpeechRequest) -> Result<Synthesis, Error> {
        if req.input.trim().is_empty() {
            return Err(Error::Invalid("Speech input must be nonempty"));
        }
        self.tts
            .from_article(&req.model, &req.voice, &req.language, req.speed, req.input)
            .await
            .map_err(Error::from)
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
            vox_tts::Error::Busy => Self::Busy,
            vox_tts::Error::Closed
            | vox_tts::Error::WorkerInterrupted(_)
            | vox_tts::Error::WorkerUnavailable(_)
            | vox_tts::Error::Model(_) => Self::Unavailable,
            vox_tts::Error::Cancelled => Self::Internal,
        }
    }
}
