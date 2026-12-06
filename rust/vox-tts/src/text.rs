use unicode_segmentation::UnicodeSegmentation;

pub(crate) const MAX_CHUNK_CHARS: usize = 180;
pub(crate) const MAX_INPUT_BYTES: usize = 4096;
const MAX_GRAPHEME_BYTES: usize = 64;

#[derive(Default)]
pub(crate) struct TextBuffer(String);

impl TextBuffer {
    pub fn push(&mut self, text: &str) -> bool {
        self.0.push_str(text);
        self.0.len() <= MAX_INPUT_BYTES * 4
    }

    pub fn next(&mut self, end: bool) -> Option<String> {
        loop {
            let cut = split_at(&self.0, end)?;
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

fn split_at(text: &str, end: bool) -> Option<usize> {
    if text.is_empty() {
        return None;
    }
    if let Some((index, _)) = text.grapheme_indices(true).nth(MAX_CHUNK_CHARS) {
        let word_break = text[..index]
            .char_indices()
            .rfind(|(position, symbol)| *position >= index / 2 && symbol.is_whitespace())
            .map(|(position, symbol)| position + symbol.len_utf8());
        let sentence = text.split_sentence_bounds().next()?;
        if sentence.len() <= index {
            return Some(sentence.len());
        }
        return Some(word_break.unwrap_or(index));
    }
    let first = text.split_sentence_bounds().next()?;
    if first.len() < text.len() || end || ends_sentence(first) {
        return Some(first.len());
    }
    None
}

fn ends_sentence(text: &str) -> bool {
    text.trim_end().ends_with(['!', '?'])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_does_not_wait_for_end_of_the_request() {
        let mut text = TextBuffer::default();
        text.push("First sentence. Second");
        assert_eq!(text.next(false).as_deref(), Some("First sentence. "));
        assert_eq!(text.next(false), None);
        text.push(" sentence.");
        assert_eq!(text.next(true).as_deref(), Some("Second sentence."));
    }

    #[test]
    fn long_input_does_not_drop_text_or_split_combining_marks() {
        let input = "re\u{301}sume\u{301} ".repeat(220);
        let mut text = TextBuffer::default();
        text.push(&input);
        let mut output = String::new();
        while let Some(chunk) = text.next(true) {
            assert!(chunk.graphemes(true).count() <= MAX_CHUNK_CHARS);
            output.push_str(&chunk);
        }
        assert_eq!(output, input);
    }
}
