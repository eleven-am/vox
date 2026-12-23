//! One pause's Smart Turn score and the endpoint verdict it yields.

use std::time::Duration;

use tokio::{sync::oneshot, task::JoinHandle, time::timeout};

use super::EndpointVerdict;
use crate::{endpoint_calibration::MAX_RESUME_RISK, Error, Result, SmartTurn};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;

const SCORE_DEADLINE: Duration = Duration::from_secs(3);

/// The acoustic score of the current pause and whether a hold was reported.
pub(super) struct PauseScore {
    acoustic: AcousticScore,
    reported_hold: bool,
    #[cfg(feature = "turn-replay")]
    pub(super) trace: Option<PauseTrace>,
}

enum AcousticScore {
    Pending(PendingScore),
    Ready(f32),
}

struct PendingScore {
    worker: JoinHandle<()>,
    receiver: oneshot::Receiver<Result<f32>>,
    #[cfg(feature = "turn-replay")]
    trace: Option<PauseTrace>,
}

impl Drop for PendingScore {
    fn drop(&mut self) {
        self.worker.abort();
        #[cfg(feature = "turn-replay")]
        if let Some(trace) = &self.trace {
            trace.detector_cancelled();
        }
    }
}

impl PauseScore {
    /// Scores `audio` on a background task with a three-second deadline.
    pub(super) fn in_background(
        model: &SmartTurn,
        audio: Vec<f32>,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) -> Self {
        let model = model.clone();
        let (sender, receiver) = oneshot::channel();
        #[cfg(feature = "turn-replay")]
        let scoring_trace = trace.clone();
        let worker = tokio::spawn(async move {
            let result = timeout(
                SCORE_DEADLINE,
                model.score_owned(
                    audio,
                    #[cfg(feature = "turn-replay")]
                    scoring_trace.clone(),
                ),
            )
            .await
            .unwrap_or_else(|_| {
                Err(Error::Model(
                    "Smart Turn exceeded its scoring deadline".into(),
                ))
            });
            #[cfg(feature = "turn-replay")]
            if let (Some(trace), Ok(probability)) = (&scoring_trace, &result) {
                trace.score_ready(*probability);
            }
            let _ = sender.send(result);
        });
        Self {
            acoustic: AcousticScore::Pending(PendingScore {
                worker,
                receiver,
                #[cfg(feature = "turn-replay")]
                trace: trace.clone(),
            }),
            reported_hold: false,
            #[cfg(feature = "turn-replay")]
            trace,
        }
    }

    /// Scores `audio` before returning, for replay collection.
    #[cfg(feature = "turn-replay")]
    pub(super) fn synchronously(
        model: &SmartTurn,
        audio: &[f32],
        trace: Option<PauseTrace>,
        request_cursor: u64,
        request_pause_samples: u64,
    ) -> Result<Self> {
        if let Some(trace) = &trace {
            trace.detector_started();
        }
        let probability = model.score(audio)?;
        if let Some(trace) = &trace {
            trace.detector_finished();
            trace.score_ready(probability);
            trace.score_seen(request_cursor, request_pause_samples);
        }
        Ok(Self {
            acoustic: AcousticScore::Ready(probability),
            reported_hold: false,
            trace,
        })
    }

    /// The acoustic score, or `None` while it is still being computed.
    pub(super) fn acoustic_score(
        &mut self,
        #[cfg(feature = "turn-replay")] cursor: u64,
        #[cfg(feature = "turn-replay")] pause_samples: u64,
    ) -> Result<Option<f32>> {
        let pending = match &mut self.acoustic {
            AcousticScore::Ready(probability) => return Ok(Some(*probability)),
            AcousticScore::Pending(pending) => pending,
        };
        let probability = match pending.receiver.try_recv() {
            Ok(result) => result?,
            Err(oneshot::error::TryRecvError::Empty) => return Ok(None),
            Err(oneshot::error::TryRecvError::Closed) => {
                return Err(Error::Model("Smart Turn scoring stopped".into()))
            }
        };
        #[cfg(feature = "turn-replay")]
        {
            pending.trace = None;
            if let Some(trace) = &self.trace {
                trace.score_seen(cursor, pause_samples);
            }
        }
        self.acoustic = AcousticScore::Ready(probability);
        Ok(Some(probability))
    }

    /// The verdict for a pause with this resume risk.
    ///
    /// A release is reported only when `can_release`; a hold is reported once
    /// per pause. Otherwise there is nothing new to report.
    pub(super) fn decide(
        &mut self,
        resume_risk: f32,
        can_release: bool,
    ) -> Option<EndpointVerdict> {
        let release = resume_risk <= MAX_RESUME_RISK;
        if release {
            if !can_release {
                return None;
            }
        } else if std::mem::replace(&mut self.reported_hold, true) {
            return None;
        }
        Some(EndpointVerdict {
            probability: 1.0 - resume_risk,
            release,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::turn_endpoint::ENDPOINT_COMPLETION_THRESHOLD;

    #[tokio::test]
    async fn one_acoustic_score_can_first_hold_then_release_only_when_decode_is_ready() {
        let (sender, receiver) = oneshot::channel();
        let mut pause = PauseScore {
            acoustic: AcousticScore::Pending(PendingScore {
                worker: tokio::spawn(std::future::pending()),
                receiver,
                #[cfg(feature = "turn-replay")]
                trace: None,
            }),
            reported_hold: false,
            #[cfg(feature = "turn-replay")]
            trace: None,
        };
        let score = |pause: &mut PauseScore| {
            pause
                .acoustic_score(
                    #[cfg(feature = "turn-replay")]
                    6_400,
                    #[cfg(feature = "turn-replay")]
                    6_400,
                )
                .unwrap()
        };
        assert_eq!(score(&mut pause), None);
        sender.send(Ok(0.8)).unwrap();
        assert_eq!(score(&mut pause), Some(0.8));
        let high_risk = (1.0 + MAX_RESUME_RISK) / 2.0;
        let hold = pause.decide(high_risk, false).unwrap();
        assert!(!hold.release);
        assert_eq!(hold.probability, 1.0 - high_risk);
        assert!(pause.decide(high_risk, true).is_none());
        assert!(pause.decide(MAX_RESUME_RISK, false).is_none());
        assert_eq!(score(&mut pause), Some(0.8));
        let commit = pause.decide(MAX_RESUME_RISK, true).unwrap();
        assert!(commit.release);
        assert_eq!(commit.probability, ENDPOINT_COMPLETION_THRESHOLD);
    }
}
