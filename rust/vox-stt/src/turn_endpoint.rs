use std::time::Duration;

use tokio::{sync::oneshot, task::JoinHandle, time::timeout};

use crate::{smart_turn::COMPLETE_THRESHOLD, Error, Result, SmartTurn, SAMPLE_RATE};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::{PauseOutcome, PauseTrace};

const MAX_SCORE_TAIL: u64 = SAMPLE_RATE as u64 / 5;
const SCORE_DEADLINE: Duration = Duration::from_secs(3);

#[derive(Clone, Copy)]
pub(crate) struct EndpointVerdict {
    pub probability: f32,
    pub complete: bool,
}

impl EndpointVerdict {
    fn new(probability: f32) -> Self {
        Self {
            probability,
            complete: probability > COMPLETE_THRESHOLD,
        }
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
    score: Option<Score>,
}

struct Score {
    worker: JoinHandle<()>,
    receiver: oneshot::Receiver<Result<f32>>,
    reported: bool,
    #[cfg(feature = "turn-replay")]
    trace: Option<PauseTrace>,
}

impl Drop for Score {
    fn drop(&mut self) {
        self.worker.abort();
        #[cfg(feature = "turn-replay")]
        if !self.reported {
            if let Some(trace) = &self.trace {
                trace.detector_cancelled();
            }
        }
    }
}

impl Score {
    fn poll(&mut self) -> Result<Option<EndpointVerdict>> {
        if self.reported {
            return Ok(None);
        }
        let probability = match self.receiver.try_recv() {
            Ok(result) => result?,
            Err(oneshot::error::TryRecvError::Empty) => return Ok(None),
            Err(oneshot::error::TryRecvError::Closed) => {
                return Err(Error::Model("Smart Turn scoring stopped".into()))
            }
        };
        self.reported = true;
        Ok(Some(EndpointVerdict::new(probability)))
    }
}

impl TurnEndpoint {
    pub(crate) fn new(model: SmartTurn) -> Self {
        Self { model, score: None }
    }

    pub(crate) fn start(
        &mut self,
        audio: Vec<f32>,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) {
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
        self.score = Some(Score {
            worker,
            receiver,
            reported: false,
            #[cfg(feature = "turn-replay")]
            trace,
        });
    }

    pub(crate) fn resume(&mut self) {
        self.score = None;
    }

    #[cfg(feature = "turn-replay")]
    pub(crate) fn observe_resumption(&self, cursor: u64) {
        if let Some(trace) = self.score.as_ref().and_then(|score| score.trace.as_ref()) {
            trace.close(PauseOutcome::Resumed { cursor });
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
        #[cfg(feature = "turn-replay")] confirmed_silence: u64,
        #[cfg(feature = "turn-replay")] cursor: u64,
    ) -> Result<Option<EndpointVerdict>> {
        let Some(score) = &mut self.score else {
            return Err(Error::Model("missing Smart Turn score for pause".into()));
        };
        let Some(verdict) = score.poll()? else {
            return Ok(None);
        };
        #[cfg(feature = "turn-replay")]
        if let Some(trace) = &score.trace {
            trace.score_seen(cursor, confirmed_silence);
        }
        Ok(Some(verdict))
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

    #[test]
    fn only_a_probability_above_the_model_threshold_commits() {
        assert!(EndpointVerdict::new(0.51).complete);
        assert!(EndpointVerdict::new(1.0).complete);
        assert!(!EndpointVerdict::new(0.5).complete);
        assert!(!EndpointVerdict::new(0.0).complete);
    }

    #[tokio::test]
    async fn a_ready_model_verdict_is_reported_once_and_never_reclassified_by_time() {
        for (probability, complete) in [(0.8, true), (0.5, false), (0.2, false)] {
            let (sender, receiver) = oneshot::channel();
            let mut score = Score {
                worker: tokio::spawn(std::future::pending()),
                receiver,
                reported: false,
                #[cfg(feature = "turn-replay")]
                trace: None,
            };
            assert!(score.poll().unwrap().is_none());
            sender.send(Ok(probability)).unwrap();
            let verdict = score.poll().unwrap().unwrap();
            assert_eq!(verdict.probability, probability);
            assert_eq!(verdict.complete, complete);
            assert!(score.poll().unwrap().is_none());
        }
    }
}
