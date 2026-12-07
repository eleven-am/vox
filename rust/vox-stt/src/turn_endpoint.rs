use std::time::Duration;

use tokio::{sync::oneshot, task::JoinHandle, time::timeout};

use crate::{smart_turn::COMPLETE_THRESHOLD, Error, Result, SmartTurn, SAMPLE_RATE};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;

pub(crate) const MAX_SILENCE: u64 = SAMPLE_RATE as u64 * 35 / 10;
const MAX_SCORE_TAIL: u64 = SAMPLE_RATE as u64 / 5;
const CONFIDENT_END: f32 = 0.85;
const CONFIRM_DECLARATION: u64 = SAMPLE_RATE as u64 * 21 / 10;
const CONFIRM_UNCERTAIN: u64 = SAMPLE_RATE as u64 * 30 / 10;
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextEvidence {
    Direct,
    Declaration,
    Open,
    Empty,
}

impl TextEvidence {
    pub(crate) fn from_transcript(text: &str) -> Self {
        let words: Vec<_> = text
            .split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’')
            .filter(|word| !word.is_empty())
            .map(str::to_lowercase)
            .collect();
        let Some(last) = words.last().map(String::as_str) else {
            return Self::Empty;
        };
        if matches!(
            last,
            "a" | "an"
                | "the"
                | "to"
                | "for"
                | "with"
                | "of"
                | "from"
                | "and"
                | "or"
                | "but"
                | "because"
                | "if"
                | "when"
                | "than"
                | "that"
                | "my"
                | "your"
                | "our"
                | "their"
                | "its"
                | "would"
                | "could"
                | "should"
        ) || text.trim_end().ends_with([',', ':', ';', '…'])
        {
            return Self::Open;
        }
        let direct_reply = matches!(words.as_slice(), [word] if matches!(word.as_str(),
            "yes" | "no" | "okay" | "ok" | "sure" | "correct" | "right" | "stop" | "wait" | "cancel"))
            || matches!(words.as_slice(), [first, second] if matches!(
                (first.as_str(), second.as_str()), ("thank", "you") | ("go", "ahead") | ("no", "thanks")));
        if direct_reply
            || text
                .trim_end_matches(['"', '”', '’', ')', ']', ' '])
                .ends_with('?')
        {
            Self::Direct
        } else {
            Self::Declaration
        }
    }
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
                    scoring_trace,
                ),
            )
            .await
            .unwrap_or_else(|_| {
                Err(Error::Model(
                    "Smart Turn exceeded its scoring deadline".into(),
                ))
            });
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

    pub(crate) fn release(
        &mut self,
        silence: u64,
        text: Option<TextEvidence>,
    ) -> Result<Option<f32>> {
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
        let release = release(score.probability, silence, text)?;
        if release.is_some() {
            self.resume();
        }
        Ok(release)
    }
}

fn release(
    probability: Option<f32>,
    silence: u64,
    text: Option<TextEvidence>,
) -> Result<Option<f32>> {
    let Some(probability) = probability else {
        return Ok(None);
    };
    if silence >= MAX_SILENCE {
        return Ok(Some(probability));
    }
    let Some(text) = text else {
        return Ok(None);
    };
    let required = match text {
        TextEvidence::Empty => 0,
        TextEvidence::Direct if probability >= CONFIDENT_END => 0,
        TextEvidence::Declaration if probability >= CONFIDENT_END => CONFIRM_DECLARATION,
        TextEvidence::Direct | TextEvidence::Declaration if probability > COMPLETE_THRESHOLD => {
            CONFIRM_UNCERTAIN
        }
        _ => MAX_SILENCE,
    };
    Ok((silence >= required).then_some(probability))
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
    fn ambiguous_scores_hold_but_unavailable_scores_do_not_silently_complete() {
        let text = Some(TextEvidence::Direct);
        assert_eq!(
            release(Some(0.9), SAMPLE_RATE as u64, text).unwrap(),
            Some(0.9)
        );
        assert_eq!(
            release(Some(0.4), SAMPLE_RATE as u64 * 3, text).unwrap(),
            None
        );
        assert_eq!(release(Some(0.4), MAX_SILENCE, text).unwrap(), Some(0.4));
        assert_eq!(release(None, MAX_SILENCE, text).unwrap(), None);
        assert_eq!(release(Some(0.99), MAX_SILENCE - 1, None).unwrap(), None);
        assert_eq!(release(Some(0.99), MAX_SILENCE, None).unwrap(), Some(0.99));
    }

    #[test]
    fn a_confident_acoustic_score_cannot_commit_an_open_phrase_early() {
        for text in [
            "Send it to.",
            "I was thinking about the",
            "We should probably call Alex,",
        ] {
            let evidence = Some(TextEvidence::from_transcript(text));
            assert_eq!(
                release(Some(0.99), MAX_SILENCE - 1, evidence).unwrap(),
                None,
                "{text}"
            );
            assert_eq!(
                release(Some(0.99), MAX_SILENCE, evidence).unwrap(),
                Some(0.99),
                "{text}"
            );
        }
    }

    #[test]
    fn a_clear_short_reply_keeps_the_fast_path_and_a_declaration_does_not() {
        let direct = Some(TextEvidence::from_transcript("Yes."));
        let declaration = Some(TextEvidence::from_transcript("Saturday, August fifteenth."));
        assert_eq!(release(Some(0.9), 16000, direct).unwrap(), Some(0.9));
        assert_eq!(release(Some(0.9), 16000, declaration).unwrap(), None);
        assert_eq!(
            release(Some(0.9), CONFIRM_DECLARATION, declaration).unwrap(),
            Some(0.9)
        );
        assert_eq!(
            release(Some(0.7), CONFIRM_UNCERTAIN - 1, direct).unwrap(),
            None
        );
        assert_eq!(
            release(Some(0.7), CONFIRM_UNCERTAIN, direct).unwrap(),
            Some(0.7)
        );
    }

    #[test]
    fn numbers_are_not_discarded_when_classifying_the_end_of_an_utterance() {
        assert!(TextEvidence::from_transcript("Set it to 42.") == TextEvidence::Declaration);
        assert!(TextEvidence::from_transcript("No. 5") == TextEvidence::Declaration);
    }
}
