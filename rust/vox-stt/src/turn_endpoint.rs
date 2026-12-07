use tokio::{sync::oneshot, task::JoinHandle};

use crate::{smart_turn::COMPLETE_THRESHOLD, Error, Result, SmartTurn, SAMPLE_RATE};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;

pub(crate) const MAX_SILENCE: u64 = SAMPLE_RATE as u64 * 35 / 10;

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
            let result = model
                .score_owned(
                    audio,
                    #[cfg(feature = "turn-replay")]
                    scoring_trace,
                )
                .await;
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

    pub(crate) fn release(&mut self, silence: u64) -> Result<Option<f32>> {
        let Some(score) = &mut self.score else {
            return Err(Error::Model("missing Smart Turn score for pause".into()));
        };
        if score.probability.is_none() {
            match score.receiver.try_recv() {
                Ok(result) => score.probability = Some(result?),
                Err(oneshot::error::TryRecvError::Empty) => (),
                Err(oneshot::error::TryRecvError::Closed) => {
                    return Err(Error::Model("Smart Turn scoring stopped".into()))
                }
            }
        }
        let release = release(score.probability, silence)?;
        if release.is_some() {
            self.resume();
        }
        Ok(release)
    }
}

fn release(probability: Option<f32>, silence: u64) -> Result<Option<f32>> {
    match (probability, silence >= MAX_SILENCE) {
        (Some(p), ceiling) if p > COMPLETE_THRESHOLD || ceiling => Ok(Some(p)),
        (None, true) => Err(Error::Model("Smart Turn exceeded the turn deadline".into())),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambiguous_scores_hold_but_unavailable_scores_do_not_silently_complete() {
        assert_eq!(release(Some(0.9), SAMPLE_RATE as u64).unwrap(), Some(0.9));
        assert_eq!(release(Some(0.4), SAMPLE_RATE as u64 * 3).unwrap(), None);
        assert_eq!(release(Some(0.4), MAX_SILENCE).unwrap(), Some(0.4));
        assert!(release(None, MAX_SILENCE).is_err());
    }
}
