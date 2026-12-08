use std::time::Duration;

use tokio::{sync::oneshot, task::JoinHandle, time::timeout};

use crate::{smart_turn::COMPLETE_THRESHOLD, Error, Result, SmartTurn, SAMPLE_RATE};

#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;

pub(crate) const MAX_SILENCE: u64 = SAMPLE_RATE as u64 * 42 / 10;
pub(crate) const FALLBACK_SILENCE: u64 = SAMPLE_RATE as u64 * 35 / 10;
const MAX_SCORE_TAIL: u64 = SAMPLE_RATE as u64 / 5;
const CONFIDENT_END: f32 = 0.85;
const CONFIDENT_COMPLETE_STATEMENT: f32 = 0.95;
const CONFIDENT_CONFIRMATION: f32 = 0.96;
const COMPLETE_STATEMENT_MIN_WORDS: usize = 8;
const CONFIRM_COMPLETE_STATEMENT: u64 = SAMPLE_RATE as u64 * 12 / 10;
const CONFIRM_EXPLICIT: u64 = SAMPLE_RATE as u64 * 15 / 10;
const CONFIRM_STATEMENT: u64 = SAMPLE_RATE as u64 * 21 / 10;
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
    ExplicitConfirmation,
    CompleteStatement,
    Statement,
    MayContinue,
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
            return Self::MayContinue;
        }
        let ending = text.trim_end().trim_end_matches(['"', '”', '’', ')', ']']);
        if ending.ends_with('?') {
            return Self::Direct;
        }
        if is_explicit_confirmation(&words) {
            return Self::ExplicitConfirmation;
        }
        if is_acknowledgment(&words) {
            return Self::Statement;
        }
        match words.as_slice() {
            [word] => match word.as_str() {
                "stop" | "wait" | "cancel" => Self::Direct,
                _ => Self::MayContinue,
            },
            [first, second]
                if matches!(
                    (first.as_str(), second.as_str()),
                    ("thank", "you") | ("go", "ahead") | ("no", "thanks")
                ) =>
            {
                Self::Direct
            }
            [_, _] | [_, _, _] => Self::MayContinue,
            _ if words.len() >= COMPLETE_STATEMENT_MIN_WORDS
                && ending.ends_with(['.', '!'])
                && !ending.ends_with("...") =>
            {
                Self::CompleteStatement
            }
            _ => Self::Statement,
        }
    }
}

fn is_explicit_confirmation(words: &[String]) -> bool {
    match words {
        [word] => word == "correct",
        [first, second] => first == "yes" && second == "correct",
        _ => false,
    }
}

fn is_acknowledgment(words: &[String]) -> bool {
    let Some((first, rest)) = words.split_first() else {
        return false;
    };
    if !matches!(
        first.as_str(),
        "yes" | "no" | "okay" | "ok" | "sure" | "correct" | "right"
    ) {
        return false;
    }
    match rest {
        [] => true,
        [second] => matches!(second.as_str(), "correct" | "sir" | "ma'am" | "ma’am"),
        _ => false,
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
    let required = match text {
        Some(TextEvidence::Empty) => 0,
        Some(TextEvidence::Direct) if probability >= CONFIDENT_END => 0,
        Some(TextEvidence::ExplicitConfirmation) if probability >= CONFIDENT_CONFIRMATION => {
            CONFIRM_EXPLICIT
        }
        Some(TextEvidence::CompleteStatement) if probability >= CONFIDENT_COMPLETE_STATEMENT => {
            CONFIRM_COMPLETE_STATEMENT
        }
        Some(
            TextEvidence::ExplicitConfirmation
            | TextEvidence::CompleteStatement
            | TextEvidence::Statement,
        ) if probability >= CONFIDENT_END =>
        {
            CONFIRM_STATEMENT
        }
        Some(
            TextEvidence::Direct
            | TextEvidence::ExplicitConfirmation
            | TextEvidence::CompleteStatement
            | TextEvidence::Statement,
        ) if probability > COMPLETE_THRESHOLD => CONFIRM_UNCERTAIN,
        Some(TextEvidence::MayContinue) | None => MAX_SILENCE,
        _ => FALLBACK_SILENCE,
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
        assert_eq!(
            release(Some(0.4), FALLBACK_SILENCE, text).unwrap(),
            Some(0.4)
        );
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
    fn a_confident_short_fragment_cannot_commit_before_the_continuation_window() {
        for (text, score, resumed_after_ms) in [
            ("Saturday, August fifteenth.", 0.98846483, 4_136),
            ("Tomorrow morning.", 0.95, 2500),
        ] {
            let evidence = Some(TextEvidence::from_transcript(text));
            let resumed_after = u64::from(SAMPLE_RATE) * resumed_after_ms / 1000;
            assert_eq!(
                release(Some(score), resumed_after, evidence).unwrap(),
                None,
                "{text}"
            );
            assert_eq!(
                release(Some(score), MAX_SILENCE, evidence).unwrap(),
                Some(score),
                "{text}"
            );
        }
    }

    #[test]
    fn an_acknowledgment_waits_for_the_statement_boundary() {
        for (text, score) in [
            ("Yes.", 0.9759293),
            ("Okay.", 0.95),
            ("No.", 0.95),
            ("Yes, sir.", 0.9719372),
            ("No, ma’am.", 0.95),
        ] {
            let evidence = Some(TextEvidence::from_transcript(text));
            assert_eq!(
                release(Some(score), CONFIRM_STATEMENT - 1, evidence).unwrap(),
                None,
                "{text}"
            );
            assert_eq!(
                release(Some(score), CONFIRM_STATEMENT, evidence).unwrap(),
                Some(score),
                "{text}"
            );
        }
    }

    #[test]
    fn only_a_high_confidence_explicit_confirmation_releases_at_the_shorter_boundary() {
        for text in ["Correct.", "Yes, correct."] {
            let evidence = Some(TextEvidence::from_transcript(text));
            assert_eq!(
                release(Some(0.98), CONFIRM_EXPLICIT - 1, evidence).unwrap(),
                None
            );
            assert_eq!(
                release(Some(0.98), CONFIRM_EXPLICIT, evidence).unwrap(),
                Some(0.98)
            );
            assert_eq!(
                release(Some(0.95), CONFIRM_EXPLICIT, evidence).unwrap(),
                None
            );
            assert_eq!(
                release(Some(0.95), CONFIRM_STATEMENT, evidence).unwrap(),
                Some(0.95)
            );
        }
    }

    #[test]
    fn a_clear_question_or_command_does_not_wait_for_the_continuation_window() {
        for text in ["Are you ready?", "Stop.", "Go ahead.", "No, thanks."] {
            let evidence = Some(TextEvidence::from_transcript(text));
            assert_eq!(
                release(Some(0.9), u64::from(SAMPLE_RATE), evidence).unwrap(),
                Some(0.9),
                "{text}"
            );
        }
        let direct = Some(TextEvidence::from_transcript("Are you ready?"));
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
    fn a_longer_declaration_keeps_its_existing_confirmation_window() {
        let declaration = Some(TextEvidence::from_transcript(
            "I will be here tomorrow morning.",
        ));
        assert_eq!(
            release(Some(0.9), CONFIRM_STATEMENT - 1, declaration).unwrap(),
            None
        );
        assert_eq!(
            release(Some(0.9), CONFIRM_STATEMENT, declaration).unwrap(),
            Some(0.9)
        );
    }

    #[test]
    fn only_a_confident_complete_statement_uses_the_faster_statement_window() {
        let text = "I have already sent the revised schedule to everyone.";
        let evidence = Some(TextEvidence::from_transcript(text));
        assert_eq!(
            release(Some(0.98), CONFIRM_COMPLETE_STATEMENT - 1, evidence).unwrap(),
            None
        );
        assert_eq!(
            release(Some(0.98), CONFIRM_COMPLETE_STATEMENT, evidence).unwrap(),
            Some(0.98)
        );
        assert_eq!(
            release(Some(0.94), CONFIRM_STATEMENT - 1, evidence).unwrap(),
            None
        );
        assert_eq!(
            release(Some(0.94), CONFIRM_STATEMENT, evidence).unwrap(),
            Some(0.94)
        );

        for unfinished in [
            "I have already sent the revised schedule to everyone",
            "I have already sent the revised schedule to everyone...",
            "I have already sent the revised schedule to everyone,",
            "I have already sent the revised schedule to everyone but.",
        ] {
            let evidence = Some(TextEvidence::from_transcript(unfinished));
            assert_eq!(
                release(Some(0.99), CONFIRM_COMPLETE_STATEMENT, evidence).unwrap(),
                None,
                "{unfinished}"
            );
        }
    }

    #[test]
    fn numbers_are_not_discarded_when_classifying_the_end_of_an_utterance() {
        assert!(TextEvidence::from_transcript("Set it to 42.") == TextEvidence::Statement);
        assert!(TextEvidence::from_transcript("No. 5") == TextEvidence::MayContinue);
    }
}
