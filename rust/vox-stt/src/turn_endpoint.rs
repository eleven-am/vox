use std::time::Duration;

use tokio::{sync::oneshot, task::JoinHandle, time::timeout};

use crate::{Error, Result, SmartTurn, SAMPLE_RATE};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::{PauseOutcome, PauseTrace};

pub(crate) const CONTINUATION_GUARD: u64 = SAMPLE_RATE as u64 * 42 / 10;
const MAX_SCORE_TAIL: u64 = SAMPLE_RATE as u64 / 5;
const SCORE_DEADLINE: Duration = Duration::from_secs(3);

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
    probability: Option<f32>,
    #[cfg(feature = "turn-replay")]
    trace: Option<PauseTrace>,
}

impl Drop for Score {
    fn drop(&mut self) {
        self.worker.abort();
        #[cfg(feature = "turn-replay")]
        if self.probability.is_none() {
            if let Some(trace) = &self.trace {
                trace.detector_cancelled();
            }
        }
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
            probability: None,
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

    pub(crate) fn release(
        &mut self,
        silence: u64,
        #[cfg(feature = "turn-replay")] cursor: u64,
    ) -> Result<Option<f32>> {
        let Some(score) = &mut self.score else {
            return Err(Error::Model("missing Smart Turn score for pause".into()));
        };
        if score.probability.is_none() {
            match score.receiver.try_recv() {
                Ok(result) => {
                    score.probability = Some(result?);
                    #[cfg(feature = "turn-replay")]
                    if let Some(trace) = &score.trace {
                        trace.score_seen(cursor, silence);
                    }
                }
                Err(oneshot::error::TryRecvError::Empty) => (),
                Err(oneshot::error::TryRecvError::Closed) => {
                    return Err(Error::Model("Smart Turn scoring stopped".into()))
                }
            }
        }
        let release = release(score.probability, silence);
        if release.is_some() {
            #[cfg(feature = "turn-replay")]
            if let Some(trace) = &score.trace {
                trace.close(PauseOutcome::Committed { cursor });
            }
            self.resume();
        }
        Ok(release)
    }
}

fn release(probability: Option<f32>, silence: u64) -> Option<f32> {
    probability.filter(|_| silence >= CONTINUATION_GUARD)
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
    fn a_confident_false_endpoint_cannot_commit_before_speech_resumes() {
        let resumed_after = u64::from(SAMPLE_RATE) * 4_136 / 1_000;
        assert_eq!(release(Some(0.98846483), resumed_after), None);
    }

    #[test]
    fn every_score_uses_the_same_confirmed_silence_boundary() {
        for score in [0.0, 0.5, 0.845, 0.98846483, 1.0] {
            assert_eq!(release(Some(score), CONTINUATION_GUARD - 1), None);
            assert_eq!(release(Some(score), CONTINUATION_GUARD), Some(score));
        }
        assert_eq!(release(None, CONTINUATION_GUARD), None);
    }
}
