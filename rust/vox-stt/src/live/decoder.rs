//! The session's single decode slot: dispatching final, evidence and partial
//! decodes to the scheduler, cancelling superseded ones, and classifying results.

use std::{future::Future, pin::Pin, time::Instant};

use super::{
    decoded::{Decoded, RecognizedWindow},
    events::EvidenceRequest,
    evidence::EvidenceScan,
    silence::DecodeAudio,
    window::{AudioWindow, PauseId},
};
#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;
use crate::{parakeet::Recognition, scheduler::Admission, stitch::Window, Error, Result};

type DecodeFuture = Pin<Box<dyn Future<Output = Result<Recognition>> + Send>>;

/// Holds at most one in-flight decode for a session.
///
/// Dropping or replacing the running decode removes it from the scheduler's
/// queue. A final decode failing with anything other than an
/// utterance-scoped error leaves the decoder `Failed`.
pub(super) enum LiveDecoder {
    Idle(Admission),
    Running(InFlightDecode),
    Failed,
}

pub(super) struct InFlightDecode {
    admission: Admission,
    purpose: DecodePurpose,
    work: DecodeFuture,
}

#[derive(Clone, Copy)]
enum DecodePurpose {
    Final(DecodeSpan),
    Evidence(EvidenceScan),
    Partial(PartialSpan),
}

/// The span a partial decode covers and when it was dispatched.
#[derive(Clone, Copy)]
pub(super) struct PartialSpan {
    pub(super) start_sample: u64,
    pub(super) end_sample: u64,
    pub(super) speech_start: u64,
    pub(super) word_timestamps: bool,
    pub(super) started: Instant,
}

#[derive(Clone, Copy)]
struct DecodeSpan {
    start_sample: u64,
    end_sample: u64,
    pause: Option<PauseId>,
    speech_onset: Option<u64>,
}

impl LiveDecoder {
    pub(super) fn new(admission: Admission) -> Self {
        Self::Idle(admission)
    }

    pub(super) fn is_running(&self) -> bool {
        matches!(self, Self::Running(_))
    }

    /// Dispatches the final decode of a turn window.
    pub(super) fn start(&mut self, window: AudioWindow) {
        let purpose = DecodePurpose::Final(DecodeSpan {
            start_sample: window.start_sample,
            end_sample: window.end_sample,
            pause: window.pause,
            speech_onset: window.speech_onset,
        });
        self.dispatch(
            window.audio,
            purpose,
            #[cfg(feature = "turn-replay")]
            window.trace,
        );
    }

    /// Dispatches an interruption-evidence scan.
    pub(super) fn start_evidence(&mut self, scan: EvidenceScan, audio: Vec<f32>) {
        self.dispatch(
            DecodeAudio::unchanged(audio),
            DecodePurpose::Evidence(scan),
            #[cfg(feature = "turn-replay")]
            None,
        );
    }

    /// Dispatches a partial decode.
    pub(super) fn start_partial(&mut self, span: PartialSpan, audio: Vec<f32>) {
        self.dispatch(
            DecodeAudio::unchanged(audio),
            DecodePurpose::Partial(span),
            #[cfg(feature = "turn-replay")]
            None,
        );
    }

    fn dispatch(
        &mut self,
        audio: DecodeAudio,
        purpose: DecodePurpose,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) {
        let Self::Idle(admission) = std::mem::replace(self, Self::Failed) else {
            unreachable!("a new decode requires an idle admission");
        };
        let mut job_admission = admission.clone();
        *self = Self::Running(InFlightDecode {
            admission,
            purpose,
            work: Box::pin(async move {
                let DecodeAudio { samples, offsets } = audio;
                match purpose {
                    DecodePurpose::Evidence(_) | DecodePurpose::Partial(_) => {
                        job_admission.decode_evidence(samples).await
                    }
                    DecodePurpose::Final(_) => {
                        let mut result = job_admission
                            .decode_live_final(
                                samples,
                                #[cfg(feature = "turn-replay")]
                                trace,
                            )
                            .await?;
                        offsets.restore(&mut result);
                        Ok(result)
                    }
                }
            }),
        });
    }

    /// Cancels a running final decode, which speech resumption superseded.
    pub(super) fn cancel_final_request(&mut self) {
        if matches!(self, Self::Running(running) if matches!(running.purpose, DecodePurpose::Final(_)))
        {
            self.cancel_request();
        }
    }

    /// Cancels a running partial decode, which the final decode supersedes.
    pub(super) fn cancel_partial_request(&mut self) {
        if matches!(self, Self::Running(running) if matches!(running.purpose, DecodePurpose::Partial(_)))
        {
            self.cancel_request();
        }
    }

    /// Cancels a running evidence scan that is no longer for the `active` request.
    pub(super) fn discard_revoked_evidence(&mut self, active: Option<EvidenceRequest>) {
        if matches!(self, Self::Running(running) if matches!(running.purpose,
            DecodePurpose::Evidence(scan) if active != Some(scan.request)))
        {
            self.cancel_request();
        }
    }

    /// Cancels whatever decode is running.
    pub(super) fn cancel_request(&mut self) {
        if let Self::Running(running) = self {
            *self = Self::Idle(running.admission.clone());
        }
    }

    /// Waits for the running decode; pending forever while idle.
    ///
    /// Returns `Ok(None)` when an optional decode (a partial, or an evidence
    /// scan refused for capacity or utterance scope) was skipped, and
    /// [`Error::Closed`] once the decoder failed.
    pub(super) async fn completed(&mut self) -> Result<Option<Decoded>> {
        let running = match self {
            Self::Idle(_) => return std::future::pending().await,
            Self::Running(running) => running,
            Self::Failed => return Err(Error::Closed),
        };
        let result = running.work.as_mut().await;
        let admission = running.admission.clone();
        let purpose = running.purpose;
        let optional_skipped = match purpose {
            DecodePurpose::Partial(_) => result.is_err(),
            DecodePurpose::Evidence(_) => result
                .as_ref()
                .is_err_and(|error| matches!(error, Error::Busy) || error.is_utterance_scoped()),
            DecodePurpose::Final(_) => false,
        };
        *self = if result.is_ok()
            || optional_skipped
            || result.as_ref().is_err_and(Error::is_utterance_scoped)
        {
            Self::Idle(admission)
        } else {
            Self::Failed
        };
        if optional_skipped {
            return Ok(None);
        }
        let recognition = result?;
        Ok(Some(match purpose {
            DecodePurpose::Final(span) => Decoded::Final(RecognizedWindow {
                start_sample: span.start_sample,
                end_sample: span.end_sample,
                pause: span.pause,
                speech_onset: span.speech_onset,
                recognition,
            }),
            DecodePurpose::Evidence(scan) => Decoded::Evidence {
                scan,
                text: recognition.text,
            },
            DecodePurpose::Partial(span) => {
                return Ok(Window::from_recognition(
                    recognition,
                    span.start_sample,
                    span.end_sample,
                )
                .into_segment(span.word_timestamps)
                .ok()
                .flatten()
                .map(|segment| Decoded::Partial {
                    segment,
                    speech_start: span.speech_start,
                    processing_ms: u32::try_from(span.started.elapsed().as_millis())
                        .unwrap_or(u32::MAX),
                }));
            }
        }))
    }
}

#[cfg(test)]
#[path = "decoder_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "decoder_superseded_tests.rs"]
mod superseded_tests;
