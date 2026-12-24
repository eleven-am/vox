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

pub(crate) fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('’', "'")
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|word| word.trim_matches('\''))
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

#[test]
fn replay_preserves_accents_when_checking_transcript_words() {
    assert_eq!(words("L'ÉTÉ, ¿sí?"), ["l'été", "sí"]);
    assert_ne!(words("sí"), words("si"));
}
