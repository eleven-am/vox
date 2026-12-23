//! Rolling partial transcripts reduced to the words not yet emitted.

/// The words of the previous partial of the current utterance.
#[derive(Default)]
pub(super) struct PartialText {
    speech_start: Option<u64>,
    previous: Vec<String>,
}

/// The new words of a partial and how many of its words came before them.
pub(super) struct PartialDelta {
    pub(super) text: String,
    pub(super) word_offset: usize,
}

impl PartialText {
    /// The new words of `text` after the overlap with the previous partial,
    /// or `None` when nothing changed; a new `speech_start` starts afresh.
    pub(super) fn update(&mut self, speech_start: u64, text: &str) -> Option<PartialDelta> {
        if self.speech_start != Some(speech_start) {
            self.speech_start = Some(speech_start);
            self.previous.clear();
        }
        let words: Vec<_> = text.split_whitespace().collect();
        let keys: Vec<_> = words
            .iter()
            .map(|word| {
                word.trim_matches(|character: char| character.is_ascii_punctuation())
                    .to_lowercase()
            })
            .collect();
        if keys == self.previous {
            return None;
        }
        let overlap = self.repeated_prefix(&keys, 1).or_else(|| {
            (1..keys.len()).find_map(|start| {
                self.repeated_prefix(&keys[start..], 2)
                    .map(|length| start + length)
            })
        });
        let offset = overlap.unwrap_or(0);
        self.previous = keys;
        (offset < words.len()).then(|| PartialDelta {
            text: words[offset..].join(" "),
            word_offset: offset,
        })
    }

    fn repeated_prefix(&self, keys: &[String], minimum: usize) -> Option<usize> {
        (minimum..=self.previous.len().min(keys.len()))
            .rev()
            .find(|count| self.previous[self.previous.len() - *count..] == keys[..*count])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_partials_emit_only_new_words_and_reset_for_new_speech() {
        let mut partial = PartialText::default();
        assert_eq!(
            partial.update(1, "some coffee").unwrap().text,
            "some coffee"
        );
        assert!(partial.update(1, "Some coffee.").is_none());
        let next = partial.update(1, "coffee is ready").unwrap();
        assert_eq!(next.text, "is ready");
        assert_eq!(next.word_offset, 1);
        assert_eq!(partial.update(2, "is ready").unwrap().text, "is ready");
        assert_eq!(
            partial.update(2, "Well is ready to go").unwrap().text,
            "to go"
        );
    }
}
