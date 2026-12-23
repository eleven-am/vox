//! The user's turn as recognition reports it, until the turn completes.

use vox_stt::TranscriptSegment;

use super::{error::Error, session::State};
use crate::speech::timestamps::Word;

const MAX_TRANSCRIPT_BYTES: usize = 64 * 1024;
const MAX_TIMED_WORDS: usize = 4096;

/// The text, timing and evidence collected for the user's current turn.
#[derive(Default)]
pub(super) struct TurnText {
    pub(super) text: String,
    pub(super) words: Vec<Word>,
    pub(super) speech_start: Option<u64>,
    pub(super) first_sample: Option<u64>,
    pub(super) probability: Option<f32>,
    /// The text of a reply retired while the user was speaking, kept to
    /// recognize the user's turn as an echo of it.
    pub(super) retired_reply: Option<String>,
    pub(super) preview: Option<TurnPreview>,
    pub(super) context_audio: Option<vox_stt::ContextAudio>,
}

/// A `turn.preview` offered for this turn; it stands only if the final ends
/// at the same sample.
#[derive(Clone, Copy)]
pub(super) struct TurnPreview {
    pub(super) id: u64,
    pub(super) end_sample: u64,
}

impl TurnText {
    /// Whether the user has started speaking in this turn.
    pub(super) fn is_in_progress(&self) -> bool {
        self.speech_start.is_some()
    }

    /// The state to report when no response is playing.
    pub(super) fn idle_state(&self) -> State {
        if self.is_in_progress() {
            State::Listening
        } else {
            State::Idle
        }
    }

    /// Adds a committed transcript segment to the turn, failing with
    /// [`Error::Busy`] before changing the turn when its text or word
    /// timestamps would exceed their limits.
    pub(super) fn append(&mut self, segment: TranscriptSegment) -> Result<(), Error> {
        let text = segment.text.trim();
        if text.is_empty() {
            return Ok(());
        }
        if self.text.len() + text.len() + 1 > MAX_TRANSCRIPT_BYTES {
            return Err(Error::Busy("turn transcript limit exceeded".into()));
        }
        if self.words.len().saturating_add(segment.words.len()) > MAX_TIMED_WORDS {
            return Err(Error::Busy("turn word timestamp limit exceeded".into()));
        }
        if !self.text.is_empty() {
            self.text.push(' ');
        }
        self.first_sample.get_or_insert(segment.start_sample);
        self.text.push_str(text);
        self.words.extend(
            segment
                .words
                .into_iter()
                .map(|word| Word::from_samples(word, 0)),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_segments_join_without_promoting_evidence_to_the_final() {
        let mut turn = TurnText::default();
        for (text, start, end) in [("", 60, 120), (" first ", 120, 200), ("second", 210, 230)] {
            turn.append(TranscriptSegment {
                text: text.into(),
                start_sample: start,
                end_sample: end,
                words: vec![vox_stt::TranscriptWord {
                    text: text.trim().into(),
                    start_sample: start,
                    end_sample: end,
                }],
            })
            .unwrap();
        }
        assert_eq!(turn.text, "first second");
        assert_eq!(turn.first_sample, Some(120));
        let words: Vec<_> = turn.words.into_iter().map(Word::into_wire).collect();
        assert_eq!(words.len(), 2);
        assert_eq!(
            (words[0].word.as_str(), words[0].start_ms, words[0].end_ms),
            ("first", 7, 12)
        );
        assert_eq!(
            (words[1].word.as_str(), words[1].start_ms, words[1].end_ms),
            ("second", 13, 14)
        );
    }

    #[test]
    fn oversized_word_timings_fail_before_changing_turn_text() {
        let word = vox_stt::TranscriptWord {
            text: "word".into(),
            start_sample: 0,
            end_sample: 320,
        };
        let mut turn = TurnText::default();
        let error = turn
            .append(TranscriptSegment {
                text: "word".into(),
                start_sample: 0,
                end_sample: 320,
                words: vec![word; MAX_TIMED_WORDS + 1],
            })
            .unwrap_err();
        assert!(matches!(error, Error::Busy(_)));
        assert!(turn.text.is_empty() && turn.words.is_empty());
    }

    #[test]
    fn stopping_assistant_audio_does_not_close_the_users_uncommitted_turn() {
        let mut turn = TurnText {
            speech_start: Some(512),
            ..Default::default()
        };
        assert!(turn.is_in_progress());
        assert!(matches!(turn.idle_state(), State::Listening));
        let _completed = std::mem::take(&mut turn);
        assert!(!turn.is_in_progress());
        assert!(matches!(turn.idle_state(), State::Idle));
    }
}
