//! What a finished live decode produced, by the purpose it was dispatched for.

use super::{
    events::{EvidenceRequest, EvidenceSource, LiveEvent},
    evidence::EvidenceScan,
    window::{PauseId, PreviewDraft},
};
use crate::{parakeet::Recognition, TranscriptSegment};

/// The result of one completed decode.
pub(super) enum Decoded {
    /// A turn window, kept until the turn publishes it.
    Final(RecognizedWindow),
    /// The text of an interruption-evidence scan.
    Evidence { scan: EvidenceScan, text: String },
    /// A provisional transcript of the speech in progress.
    Partial {
        segment: TranscriptSegment,
        speech_start: u64,
        processing_ms: u32,
    },
}

impl Decoded {
    /// Takes the interruption evidence this result supplies for the `active` request.
    ///
    /// An evidence scan answers only its own request; a final window answers
    /// a request whose speech it starts with and recognized words for.
    pub(super) fn take_interruption_evidence(
        &mut self,
        active: Option<EvidenceRequest>,
    ) -> Option<LiveEvent> {
        let active = active?;
        let (source, text) = match self {
            Self::Evidence { scan, text } if scan.request == active => {
                (scan.attempt.source(), std::mem::take(text))
            }
            Self::Final(window) if window.matches_interruption(active) => (
                EvidenceSource::PausedSpeech,
                window.recognition.text.clone(),
            ),
            _ => return None,
        };
        Some(LiveEvent::InterruptionEvidence {
            request: active,
            source,
            text,
        })
    }
}

/// A turn window with its recognized words, on the session's sample clock.
pub(super) struct RecognizedWindow {
    pub(super) start_sample: u64,
    pub(super) end_sample: u64,
    pub(super) pause: Option<PauseId>,
    pub(super) speech_onset: Option<u64>,
    pub(super) recognition: Recognition,
}

impl RecognizedWindow {
    /// The preview of this window's pause, if it ends at one and has words.
    pub(super) fn preview(&self) -> Option<PreviewDraft> {
        let pause = self.pause?;
        if self.recognition.text.trim().is_empty() {
            return None;
        }
        Some(PreviewDraft {
            id: pause,
            segment: TranscriptSegment {
                text: self.recognition.text.clone(),
                start_sample: self.start_sample,
                end_sample: self.end_sample,
                words: Vec::new(),
            },
        })
    }

    fn matches_interruption(&self, request: EvidenceRequest) -> bool {
        self.speech_onset == Some(request.speech_start)
            && request.speech_start < self.end_sample
            && !self.recognition.text.trim().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::evidence::EvidenceAttempt;

    #[test]
    fn early_decodes_report_their_attempt_only_to_the_current_candidate() {
        let request = EvidenceRequest {
            speech_start: 2_048,
            candidate_id: 3,
        };
        for (attempt, source) in [
            (EvidenceAttempt::Opening, EvidenceSource::OpeningWindow),
            (EvidenceAttempt::Retry, EvidenceSource::RetryWindow),
        ] {
            let mut decode = Decoded::Evidence {
                scan: EvidenceScan { request, attempt },
                text: "Wait please.".into(),
            };
            assert_eq!(decode.take_interruption_evidence(None), None);
            assert_eq!(
                decode.take_interruption_evidence(Some(request)),
                Some(LiveEvent::InterruptionEvidence {
                    request,
                    source,
                    text: "Wait please.".into()
                })
            );
        }
    }

    #[test]
    fn only_a_matching_pause_decode_can_supply_interruption_evidence() {
        let window = RecognizedWindow {
            start_sample: 0,
            end_sample: 8_000,
            pause: Some(PauseId(4)),
            speech_onset: Some(2_048),
            recognition: Recognition {
                text: "Stop.".into(),
                tokens: Vec::new(),
                offsets: Vec::new(),
                durations: Vec::new(),
            },
        };
        let request = EvidenceRequest {
            speech_start: 2_048,
            candidate_id: 3,
        };
        let mut decode = Decoded::Final(window);
        let evidence = Some(LiveEvent::InterruptionEvidence {
            request,
            source: EvidenceSource::PausedSpeech,
            text: "Stop.".into(),
        });
        assert_eq!(decode.take_interruption_evidence(Some(request)), evidence);
        assert_eq!(
            decode.take_interruption_evidence(Some(EvidenceRequest {
                speech_start: 4_096,
                candidate_id: 4
            })),
            None
        );
        assert_eq!(decode.take_interruption_evidence(None), None);
        let Decoded::Final(window) = decode else {
            unreachable!()
        };
        let mut decode = Decoded::Final(RecognizedWindow {
            speech_onset: None,
            ..window
        });
        assert_eq!(decode.take_interruption_evidence(Some(request)), None);
    }
}
