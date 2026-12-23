//! The events a live session publishes and the interruption-evidence handshake.

use tokio::sync::{mpsc, watch};

use crate::{context_audio::ContextAudio, Error, Result, TranscriptSegment};

/// Identifies the speech the caller wants interruption evidence for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EvidenceRequest {
    /// The sample at which the candidate interruption's speech started.
    pub speech_start: u64,
    /// The caller's identifier for the interruption candidate.
    pub candidate_id: u64,
}

/// Lets the caller start, replace or revoke the active evidence request.
///
/// Only one request is active at a time; a decode for any other request is
/// discarded instead of being published.
#[derive(Clone)]
pub struct EvidenceControl(pub(super) watch::Sender<Option<EvidenceRequest>>);

impl EvidenceControl {
    /// Makes `request` the active request, or revokes the active one with `None`.
    pub fn request(&self, request: Option<EvidenceRequest>) {
        self.0.send_replace(request);
    }

    /// Whether `request` is still the active request.
    pub fn accepts(&self, request: EvidenceRequest) -> bool {
        *self.0.borrow() == Some(request)
    }
}

/// An event published by a live session, in audio order.
#[derive(Clone, Debug, PartialEq)]
pub enum LiveEvent {
    /// A final transcript segment.
    Transcript(TranscriptSegment),
    /// A provisional transcript of the speech in progress.
    StreamPartial {
        /// The provisional text and its span.
        segment: TranscriptSegment,
        /// The onset of the utterance the partial belongs to.
        speech_start: u64,
        /// How long the partial decode took.
        processing_ms: u32,
    },
    /// The transcript of a pause that may become the end of the turn.
    TurnPreview {
        /// Identifies the pause; a later preview with the same id is not sent.
        id: u64,
        /// The transcript recognized up to the pause.
        segment: TranscriptSegment,
    },
    /// Every transcript of the utterance ending at `end_sample` was published.
    UtteranceCompleted {
        /// The sample at which the utterance ended.
        end_sample: u64,
    },
    /// The utterance audio captured for speech-context analysis.
    ContextAudio(ContextAudio),
    /// The current utterance could not be decoded, because the worker was
    /// interrupted or rejected its audio, and was dropped; the session continues.
    UtteranceDiscarded,
    /// Voice activity started.
    SpeechStarted {
        /// The sample at which speech was detected.
        sample: u64,
    },
    /// Voice activity stopped.
    SpeechStopped {
        /// The sample at which speech ended.
        sample: u64,
    },
    /// The turn-end model scored a pause.
    EndpointScored {
        /// The probability that the turn is complete.
        probability: f32,
        /// The sample at which the scored pause began.
        end_sample: u64,
        /// Whether the turn was released as complete.
        complete: bool,
    },
    /// Recognized text for the active [`EvidenceRequest`].
    InterruptionEvidence {
        /// The request the text answers.
        request: EvidenceRequest,
        /// Which audio the text was recognized from.
        source: EvidenceSource,
        /// The recognized text.
        text: String,
    },
}

/// The audio interruption evidence was recognized from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvidenceSource {
    /// The opening half second of the candidate's speech.
    OpeningWindow,
    /// The longer retry window, used when the opening window was inconclusive.
    RetryWindow,
    /// The final transcript of the candidate's speech up to a pause.
    PausedSpeech,
}

/// Sends `event` to the session output, waiting for room.
///
/// Fails with [`Error::Cancelled`] once the caller dropped the output.
pub(super) async fn emit(transcripts: &mpsc::Sender<LiveEvent>, event: LiveEvent) -> Result<()> {
    transcripts.send(event).await.map_err(|_| Error::Cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resetting_the_evidence_request_rejects_a_queued_result() {
        let control = EvidenceControl(watch::channel(None).0);
        let request = EvidenceRequest {
            speech_start: 16_000,
            candidate_id: 3,
        };
        control.request(Some(request));
        assert!(control.accepts(request));
        control.request(None);
        assert!(!control.accepts(request));
        let resumed = EvidenceRequest {
            speech_start: 32_000,
            ..request
        };
        control.request(Some(resumed));
        assert!(!control.accepts(request));
        assert!(control.accepts(resumed));
    }
}
