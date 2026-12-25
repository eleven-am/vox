//! Text limits and the cutting of text into the chunks engines render.

use unicode_segmentation::UnicodeSegmentation;

pub(crate) const MAX_CHUNK_CHARS: usize = 180;
pub(crate) const MAX_INPUT_BYTES: usize = 4096;
const MIN_OPENING_CLAUSE_CHARS: usize = 60;
const MAX_GRAPHEME_BYTES: usize = 64;
pub(crate) const MAX_CHUNK_BYTES: usize = MAX_CHUNK_CHARS * MAX_GRAPHEME_BYTES;

/// Streamed text waiting to be cut into chunks.
#[derive(Default)]
pub(crate) struct TextBuffer(String);

impl TextBuffer {
    /// Appends `text`; `false` means the buffer exceeded its byte limit.
    pub fn push(&mut self, text: &str) -> bool {
        self.0.push_str(text);
        self.0.len() <= MAX_INPUT_BYTES * 4
    }

    /// Removes and returns the next chunk to synthesize, or `None` until
    /// more text arrives. With `end`, the buffered text is final and is
    /// drained completely; with `opening_reply`, a reply's first chunk may
    /// end at an early clause so its audio starts sooner.
    pub fn next(&mut self, end: bool, opening_reply: bool) -> Option<String> {
        loop {
            let cut = split_at(&self.0, end, opening_reply)?;
            let chunk: String = self.0.drain(..cut).collect();
            if !chunk.trim().is_empty() {
                return Some(chunk);
            }
        }
    }
}

pub(crate) fn valid_input(text: &str) -> bool {
    text.len() <= MAX_INPUT_BYTES
        && !text.contains('\0')
        && text
            .graphemes(true)
            .all(|symbol| symbol.len() <= MAX_GRAPHEME_BYTES)
}

pub(crate) fn valid_chunk(text: &str) -> bool {
    !text.trim().is_empty()
        && text.len() <= MAX_CHUNK_BYTES
        && !text.contains('\0')
        && text.graphemes(true).count() <= MAX_CHUNK_CHARS
        && text
            .graphemes(true)
            .all(|symbol| symbol.len() <= MAX_GRAPHEME_BYTES)
}

/// Splits narration `text` into trimmed chunks of at most `max_chars`
/// characters, cut at the last complete sentence, else the last clause, else
/// the last word, else mid-word on a grapheme boundary. A `max_chars` of zero
/// yields the whole text as one chunk.
pub fn narration_chunks(text: &str, max_chars: usize) -> impl Iterator<Item = &str> {
    let mut remaining = text.trim();
    std::iter::from_fn(move || {
        if remaining.is_empty() {
            return None;
        }
        let cut = narration_boundary(remaining, max_chars);
        let (chunk, tail) = remaining.split_at(cut);
        remaining = tail.trim_start();
        Some(chunk.trim_end())
    })
}

fn narration_boundary(text: &str, max_chars: usize) -> usize {
    if max_chars == 0 {
        return text.len();
    }
    let Some((limit, _)) = text.char_indices().nth(max_chars) else {
        return text.len();
    };
    let hard_cut = text
        .grapheme_indices(true)
        .take_while(|(start, _)| *start <= limit)
        .last()
        .map_or(
            limit,
            |(start, grapheme)| if start == 0 { grapheme.len() } else { start },
        );
    let window = &text[..hard_cut];
    completed_sentence_boundary(window)
        .or_else(|| clause_boundaries(window).last())
        .or_else(|| word_boundary(window, 0))
        .unwrap_or(hard_cut)
}

fn completed_sentence_boundary(text: &str) -> Option<usize> {
    let mut end = 0;
    let mut boundary = None;
    for sentence in text.split_sentence_bounds() {
        end += sentence.len();
        if end < text.len()
            || sentence
                .trim_end()
                .ends_with(['.', '!', '?', '。', '！', '？', '．', '।', '؟'])
        {
            boundary = Some(end);
        }
    }
    boundary
}

fn split_at(text: &str, end: bool, opening_reply: bool) -> Option<usize> {
    let first = text.split_sentence_bounds().next()?;
    let limit = text.grapheme_indices(true).nth(MAX_CHUNK_CHARS);
    let within_limit = limit.is_none_or(|(index, _)| first.len() <= index);
    if within_limit && (first.len() < text.len() || end || ends_sentence(first)) {
        return Some(first.len());
    }
    if let Some((index, _)) = limit {
        let window = &text[..index];
        let midpoint = window.grapheme_indices(true).nth(MAX_CHUNK_CHARS / 2)?.0;
        return Some(
            clause_boundaries(window)
                .filter(|cut| *cut >= midpoint)
                .last()
                .or_else(|| word_boundary(window, midpoint))
                .unwrap_or(index),
        );
    }
    if !opening_reply {
        return None;
    }
    let (minimum, grapheme) = text
        .grapheme_indices(true)
        .nth(MIN_OPENING_CLAUSE_CHARS - 1)?;
    clause_boundaries(text).find(|cut| *cut >= minimum + grapheme.len())
}

fn clause_boundaries(text: &str) -> impl Iterator<Item = usize> + '_ {
    text.char_indices().filter_map(|(position, symbol)| {
        let end = position + symbol.len_utf8();
        (matches!(symbol, ',' | ';' | ':' | '—') && text[end..].starts_with(char::is_whitespace))
            .then_some(end)
    })
}

fn word_boundary(text: &str, minimum: usize) -> Option<usize> {
    text.grapheme_indices(true)
        .filter_map(|(position, symbol)| {
            let end = position + symbol.len();
            (position >= minimum
                && symbol.chars().all(char::is_whitespace)
                && !symbol.contains(['\u{a0}', '\u{202f}']))
            .then_some(end)
        })
        .next_back()
}

fn ends_sentence(text: &str) -> bool {
    text.trim_end().ends_with(['!', '?'])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narration_groups_sentences_without_splitting_graphemes() {
        let text = "One. Two. Trois. 猫。";
        let chunks: Vec<_> = narration_chunks(text, 11).collect();
        assert_eq!(chunks, ["One. Two.", "Trois. 猫。"]);
        assert_eq!(narration_chunks(text, 0).collect::<Vec<_>>(), [text]);
        assert_eq!(
            narration_chunks("e\u{301}x", 1).collect::<Vec<_>>(),
            ["e\u{301}", "x"]
        );
    }

    #[test]
    fn opening_does_not_wait_for_end_of_the_request() {
        let mut text = TextBuffer::default();
        text.push("First sentence. Second");
        assert_eq!(text.next(false, true).as_deref(), Some("First sentence. "));
        assert_eq!(text.next(false, false), None);
        text.push(" sentence.");
        assert_eq!(text.next(true, false).as_deref(), Some("Second sentence."));
    }

    #[test]
    fn long_input_does_not_drop_text_or_split_combining_marks() {
        let input = "re\u{301}sume\u{301} ".repeat(220);
        let mut text = TextBuffer::default();
        text.push(&input);
        let mut output = String::new();
        while let Some(chunk) = text.next(true, false) {
            assert!(chunk.graphemes(true).count() <= MAX_CHUNK_CHARS);
            output.push_str(&chunk);
        }
        assert_eq!(output, input);
    }

    #[test]
    fn long_synthesis_chunks_prefer_clause_boundaries_without_dropping_text() {
        let clause = format!("{};", "carefully ".repeat(12).trim_end());
        let tail = "review the latest draft ".repeat(8);
        let mut text = TextBuffer::default();
        text.push(&format!("{clause} {tail}"));
        assert_eq!(text.next(false, false).as_deref(), Some(clause.as_str()));
        let mut remainder = String::new();
        while let Some(chunk) = text.next(true, false) {
            remainder.push_str(&chunk);
        }
        assert_eq!(remainder, format!(" {tail}"));
    }

    #[test]
    fn short_clause_is_released_only_for_the_reply_opening() {
        let clause = "Before I send the report to everyone who worked on the project,";
        let mut text = TextBuffer::default();
        text.push(clause);
        assert_eq!(text.next(false, true), None);
        text.push(" ");
        assert_eq!(text.next(false, false), None);
        assert_eq!(text.next(false, true).as_deref(), Some(clause));
    }

    #[test]
    fn an_opening_does_not_split_a_number_or_a_clause_without_a_boundary() {
        let mut text = TextBuffer::default();
        text.push("The exact total for the shipment after all the changes was 1,250.75 at 13:");
        assert_eq!(text.next(false, true), None);
        text.push("15 that afternoon");
        assert_eq!(text.next(false, true), None);
        assert!(text
            .next(true, true)
            .unwrap()
            .ends_with("13:15 that afternoon"));
    }

    #[test]
    fn a_group_separator_is_not_a_word_boundary() {
        assert_eq!(
            word_boundary("note the number 1\u{202f}234", 0),
            Some("note the number ".len())
        );
    }

    #[test]
    fn synthesis_chunk_limit_counts_graphemes() {
        let grapheme = "e\u{301}";
        assert!(valid_chunk(&grapheme.repeat(MAX_CHUNK_CHARS)));
        assert!(!valid_chunk(&grapheme.repeat(MAX_CHUNK_CHARS + 1)));
    }
}
