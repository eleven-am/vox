use std::time::Duration;

use tokio::{sync::oneshot, task::JoinHandle, time::timeout};

use crate::{
    endpoint_calibration::{risk, MAX_RESUME_RISK},
    Error, Result, SmartTurn, SAMPLE_RATE,
};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::{PauseOutcome, PauseTrace};

const MAX_SCORE_TAIL: u64 = SAMPLE_RATE as u64 / 5;
const SCORE_DEADLINE: Duration = Duration::from_secs(3);
pub const ENDPOINT_COMPLETION_THRESHOLD: f32 = 1.0 - MAX_RESUME_RISK;

#[derive(Clone, Copy)]
pub(crate) struct EndpointVerdict {
    pub probability: f32,
    pub release: bool,
}

#[derive(Default)]
pub(crate) struct PauseHistory {
    resumed_pauses: u32,
    resumed_pause_samples: u64,
    voiced_samples: u64,
    last_voiced_end: u64,
}

impl PauseHistory {
    pub(crate) fn observe_voice(&mut self, start: u64, end: u64) {
        self.voiced_samples += end.saturating_sub(start.max(self.last_voiced_end));
        self.last_voiced_end = self.last_voiced_end.max(end);
    }

    pub(crate) fn observe_resumption(&mut self, pause_samples: u64) {
        self.resumed_pauses = self.resumed_pauses.saturating_add(1);
        self.resumed_pause_samples = self.resumed_pause_samples.saturating_add(pause_samples);
    }

    fn resume_risk(&self, smart_turn: f32, pause_samples: u64) -> f32 {
        risk(
            smart_turn,
            pause_samples,
            self.resumed_pauses,
            self.resumed_pause_samples,
            self.voiced_samples,
        )
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn trace(&self, trace: &PauseTrace) {
        trace.features(
            self.resumed_pauses,
            self.resumed_pause_samples,
            self.voiced_samples,
        );
    }
}

pub(crate) fn score_audio_span(
    speech_start: u64,
    speech_end: u64,
    cursor: u64,
) -> std::ops::Range<u64> {
    let end = cursor.min(speech_end.saturating_add(MAX_SCORE_TAIL));
    let start = speech_start.max(end.saturating_sub(crate::smart_turn::AUDIO_LIMIT as u64));
    start..end
}

pub(crate) struct TurnEndpoint {
    model: SmartTurn,
    score: Option<PauseScore>,
    scoring: Scoring,
}

enum Scoring {
    Background,
    #[cfg(feature = "turn-replay")]
    SynchronousReplay,
}

struct PauseScore {
    acoustic: AcousticScore,
    reported_hold: bool,
    #[cfg(feature = "turn-replay")]
    trace: Option<PauseTrace>,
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
    fn acoustic_score(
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

    fn decide(&mut self, resume_risk: f32, can_release: bool) -> Option<EndpointVerdict> {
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

impl TurnEndpoint {
    pub(crate) fn new(model: SmartTurn) -> Self {
        Self {
            model,
            score: None,
            scoring: Scoring::Background,
        }
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn for_collection(model: SmartTurn) -> Self {
        Self {
            scoring: Scoring::SynchronousReplay,
            ..Self::new(model)
        }
    }

    pub(crate) fn start(
        &mut self,
        audio: Vec<f32>,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
        #[cfg(feature = "turn-replay")] request_cursor: u64,
        #[cfg(feature = "turn-replay")] request_pause_samples: u64,
    ) -> Result<()> {
        self.score = Some(match self.scoring {
            Scoring::Background => self.score_in_background(
                audio,
                #[cfg(feature = "turn-replay")]
                trace,
            ),
            #[cfg(feature = "turn-replay")]
            Scoring::SynchronousReplay => {
                self.score_synchronously(&audio, trace, request_cursor, request_pause_samples)?
            }
        });
        Ok(())
    }

    #[cfg(feature = "turn-replay")]
    fn score_synchronously(
        &self,
        audio: &[f32],
        trace: Option<PauseTrace>,
        request_cursor: u64,
        request_pause_samples: u64,
    ) -> Result<PauseScore> {
        if let Some(trace) = &trace {
            trace.detector_started();
        }
        let probability = self.model.score(audio)?;
        if let Some(trace) = &trace {
            trace.detector_finished();
            trace.score_ready(probability);
            trace.score_seen(request_cursor, request_pause_samples);
        }
        Ok(PauseScore {
            acoustic: AcousticScore::Ready(probability),
            reported_hold: false,
            trace,
        })
    }

    fn score_in_background(
        &self,
        audio: Vec<f32>,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) -> PauseScore {
        let model = self.model.clone();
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
        PauseScore {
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

    pub(crate) fn resume(&mut self) {
        self.score = None;
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn observe_resumption(&self, cursor: u64, confirmed_silence: u64) {
        if let Some(trace) = self.score.as_ref().and_then(|score| score.trace.as_ref()) {
            trace.close(PauseOutcome::Resumed {
                cursor,
                confirmed_silence,
            });
        }
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn observe_eof(&self, cursor: u64, confirmed_silence: u64) {
        if let Some(trace) = self.score.as_ref().and_then(|score| score.trace.as_ref()) {
            trace.close(PauseOutcome::Eof {
                cursor,
                confirmed_silence,
            });
        }
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn observe_commit(&self, cursor: u64) {
        if let Some(trace) = self.score.as_ref().and_then(|score| score.trace.as_ref()) {
            trace.close(PauseOutcome::Committed { cursor });
        }
    }

    pub(crate) fn poll(
        &mut self,
        history: &PauseHistory,
        pause_samples: u64,
        can_release: bool,
        #[cfg(feature = "turn-replay")] cursor: u64,
    ) -> Result<Option<EndpointVerdict>> {
        let Some(score) = &mut self.score else {
            return Err(Error::Model("missing Smart Turn score for pause".into()));
        };
        let Some(acoustic_score) = score.acoustic_score(
            #[cfg(feature = "turn-replay")]
            cursor,
            #[cfg(feature = "turn-replay")]
            pause_samples,
        )?
        else {
            return Ok(None);
        };
        Ok(score.decide(
            history.resume_risk(acoustic_score, pause_samples),
            can_release,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_keeps_observed_turn_context_without_counting_a_long_pause_as_an_acoustic_cue() {
        let start = 2_000;
        let end = 34_000;
        assert_eq!(
            score_audio_span(start, end, end + 1_600),
            start..end + 1_600
        );
        assert_eq!(
            score_audio_span(start, end, end + 6_400),
            start..end + 3_200
        );
        let long_end = 12 * u64::from(SAMPLE_RATE);
        let score_end = long_end + 3_200;
        assert_eq!(
            score_audio_span(start, long_end, long_end + 8_000),
            score_end - crate::smart_turn::AUDIO_LIMIT as u64..score_end,
        );
    }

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

    #[test]
    fn pause_history_excludes_overlap_from_finalized_voiced_audio() {
        let mut history = PauseHistory::default();
        history.observe_voice(100, 1_000);
        history.observe_voice(500, 1_300);
        history.observe_resumption(4_000);
        history.observe_voice(5_300, 6_300);
        history.observe_voice(5_300, 6_000);
        assert_eq!(history.voiced_samples, 2_200);
        assert_eq!(history.resumed_pauses, 1);
        assert_eq!(history.resumed_pause_samples, 4_000);
    }
}
