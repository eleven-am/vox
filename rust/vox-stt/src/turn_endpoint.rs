use std::time::Duration;

use tokio::{sync::oneshot, task::JoinHandle, time::timeout};

#[cfg(feature = "multilingual-endpoint")]
use crate::TranscriptCompletion;
use crate::{Error, Result, SmartTurn, SAMPLE_RATE};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;

pub(crate) const CONTINUATION_GUARD: u64 = SAMPLE_RATE as u64 * 42 / 10;
const MAX_SCORE_TAIL: u64 = SAMPLE_RATE as u64 / 5;
const SCORE_DEADLINE: Duration = Duration::from_secs(3);
const ACOUSTIC_COMPLETION: f32 = 0.90;
const TRANSCRIPT_COMPLETION: f32 = 0.99;

#[derive(Clone)]
pub enum EndpointModels {
    Acoustic(SmartTurn),
    #[cfg(feature = "multilingual-endpoint")]
    Multilingual {
        acoustic: SmartTurn,
        transcript: TranscriptCompletion,
    },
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
    models: EndpointModels,
    pause: Option<PauseScores>,
}

struct PauseScores {
    acoustic: Score,
    transcript: Option<Score>,
    #[cfg(feature = "turn-replay")]
    trace: Option<PauseTrace>,
}

struct Score {
    worker: JoinHandle<()>,
    receiver: oneshot::Receiver<Result<f32>>,
    probability: Option<f32>,
}

impl Drop for Score {
    fn drop(&mut self) {
        self.worker.abort();
    }
}

impl Drop for PauseScores {
    fn drop(&mut self) {
        #[cfg(feature = "turn-replay")]
        if self.acoustic.probability.is_none() {
            if let Some(trace) = &self.trace {
                trace.detector_cancelled();
            }
        }
    }
}

impl Score {
    fn start(
        source: &'static str,
        score: impl std::future::Future<Output = Result<f32>> + Send + 'static,
    ) -> Self {
        let (sender, receiver) = oneshot::channel();
        let worker = tokio::spawn(async move {
            let result = timeout(SCORE_DEADLINE, score).await.unwrap_or_else(|_| {
                Err(Error::Model(format!(
                    "{source} exceeded its scoring deadline"
                )))
            });
            let _ = sender.send(result);
        });
        Self {
            worker,
            receiver,
            probability: None,
        }
    }

    fn take_probability(&mut self) -> Result<Option<f32>> {
        if self.probability.is_none() {
            match self.receiver.try_recv() {
                Ok(result) => self.probability = Some(result?),
                Err(oneshot::error::TryRecvError::Empty) => (),
                Err(oneshot::error::TryRecvError::Closed) => {
                    return Err(Error::Model("turn scoring worker stopped".into()))
                }
            }
        }
        Ok(self.probability)
    }
}

impl TurnEndpoint {
    pub(crate) fn new(models: EndpointModels) -> Self {
        Self {
            models,
            pause: None,
        }
    }

    pub(crate) fn start(
        &mut self,
        audio: Vec<f32>,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) {
        let model = match &self.models {
            EndpointModels::Acoustic(acoustic) => acoustic.clone(),
            #[cfg(feature = "multilingual-endpoint")]
            EndpointModels::Multilingual { acoustic, .. } => acoustic.clone(),
        };
        #[cfg(feature = "turn-replay")]
        let scoring_trace = trace.clone();
        let acoustic = Score::start("Smart Turn", async move {
            model
                .score_owned(
                    audio,
                    #[cfg(feature = "turn-replay")]
                    scoring_trace,
                )
                .await
        });
        self.pause = Some(PauseScores {
            acoustic,
            transcript: None,
            #[cfg(feature = "turn-replay")]
            trace,
        });
    }

    #[cfg(feature = "multilingual-endpoint")]
    pub(crate) fn accept_transcript(&mut self, text: &str) {
        let EndpointModels::Multilingual { transcript, .. } = &self.models else {
            return;
        };
        let Some(pause) = self
            .pause
            .as_mut()
            .filter(|pause| pause.transcript.is_none())
        else {
            return;
        };
        if text.trim().is_empty() {
            return;
        }
        let model = transcript.clone();
        let text = text.to_owned();
        pause.transcript = Some(Score::start("Transcript completion", async move {
            model.score(text).await
        }));
    }

    pub(crate) fn resume(&mut self) {
        self.pause = None;
    }

    pub(crate) fn release(&mut self, silence: u64) -> Result<Option<f32>> {
        let Some(pause) = &mut self.pause else {
            return Err(Error::Model("missing Smart Turn score for pause".into()));
        };
        let acoustic = pause.acoustic.take_probability()?;
        let transcript = match &mut pause.transcript {
            Some(score) => score.take_probability()?,
            None => None,
        };
        let release = release(acoustic, transcript, silence);
        if release.is_some() {
            #[cfg(feature = "multilingual-endpoint")]
            if matches!(self.models, EndpointModels::Multilingual { .. }) {
                eprintln!(
                    "VOX_ENDPOINT_DECISION acoustic={acoustic:?} transcript={transcript:?} confirmed_silence_ms={}",
                    silence * 1000 / u64::from(SAMPLE_RATE)
                );
            }
            self.resume();
        }
        Ok(release)
    }
}

fn release(acoustic: Option<f32>, transcript: Option<f32>, silence: u64) -> Option<f32> {
    acoustic.filter(|score| {
        silence >= CONTINUATION_GUARD
            || (*score >= ACOUSTIC_COMPLETION
                && transcript.is_some_and(|score| score >= TRANSCRIPT_COMPLETION))
    })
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
        assert_eq!(release(Some(0.98846483), Some(0.12), resumed_after), None);
    }

    #[test]
    fn every_score_uses_the_same_confirmed_silence_boundary() {
        for score in [0.0, 0.5, 0.845, 0.98846483, 1.0] {
            assert_eq!(release(Some(score), None, CONTINUATION_GUARD - 1), None);
            assert_eq!(release(Some(score), None, CONTINUATION_GUARD), Some(score));
        }
        assert_eq!(release(None, None, CONTINUATION_GUARD), None);
    }

    #[test]
    fn agreement_releases_a_complete_turn_without_the_continuation_guard() {
        let silence = u64::from(SAMPLE_RATE) * 800 / 1_000;
        assert_eq!(release(Some(0.98), Some(0.995), silence), Some(0.98));
        assert_eq!(release(Some(0.89), Some(0.995), silence), None);
        assert_eq!(release(Some(0.98), Some(0.98), silence), None);
    }
}
