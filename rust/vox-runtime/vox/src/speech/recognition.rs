//! Transcribing an uploaded recording.

use std::{fs::File, time::Instant};

use super::{DetailedTranscript, Error, TranscriptParts};
use crate::{models::Kind, speech_context, Vox};

/// An uploaded recording and how to transcribe it.
pub(crate) struct RecordingRequest {
    /// The recording, seekable.
    pub file: File,
    /// The requested recognition model; empty selects the default.
    pub model: String,
    /// Whether to analyze the recording's speech context.
    pub speech_context: bool,
    /// Whether to time each word.
    pub word_timestamps: bool,
    /// The language the client declared.
    pub language: Option<String>,
    /// The requested sampling temperature; it must be finite.
    pub temperature: f32,
    /// The container format, when the transport knows it.
    pub format: Option<vox_stt::RecordingFormat>,
}

impl Vox {
    /// Checks that `model` is a recognition model and `temperature` is finite.
    pub(crate) fn validate_recognition(&self, model: &str, temperature: f32) -> Result<(), Error> {
        self.select_requested_model(model, Kind::Stt)
            .map_err(Error::ModelSelection)?;
        if !temperature.is_finite() {
            return Err(Error::Invalid("Invalid transcription temperature"));
        }
        Ok(())
    }

    /// Transcribes `request`, keeping segments when `include_segments` or
    /// word timings are requested. Fails for an invalid request, a
    /// transcript over the response limit, and engine errors.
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

    /// Assembles the transcript of a recognized recording, analyzing its
    /// speech context when requested; without an analyzer the context is
    /// reported as failed.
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
            missing_word_durations: summary.missing_word_durations,
            segments: parts.segments,
            speech_context: context,
        }
    }
}
