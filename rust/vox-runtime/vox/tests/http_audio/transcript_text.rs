//! Transcript normalisation for comparing recognised text with expected text.

pub(crate) fn normalize(text: &str) -> String {
    text.split_whitespace()
        .map(|word| {
            word.trim_matches(|symbol: char| symbol.is_ascii_punctuation())
                .to_ascii_lowercase()
        })
        .collect::<Vec<_>>()
        .join(" ")
}
