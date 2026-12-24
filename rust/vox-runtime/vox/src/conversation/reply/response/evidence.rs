//! Classifying what the user said during a reply: a real interruption, an
//! echo of the reply, a backchannel, or not enough to tell yet.

/// What early transcript evidence says about a held interruption candidate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::conversation::reply) enum EarlyEvidence {
    /// The user is interrupting; stop the reply.
    Confirm,
    /// The microphone heard the reply itself; resume it.
    Echo,
    /// Likely user speech; keep holding the reply a little longer.
    TentativeSpeech,
    /// Not enough evidence yet.
    Pending,
}

/// Whether `text` is strong evidence of the user speaking over `generated`,
/// rather than an echo of it or a backchannel.
pub(in crate::conversation) fn strong_non_echo(text: &str, generated: &str) -> bool {
    let heard = words(text);
    let reference = words(generated);
    is_strong_non_echo(&heard, &reference)
}

fn is_strong_non_echo(words: &[String], assistant: &[String]) -> bool {
    if matches!(words, [first, second] if matches!(
        (first.as_str(), second.as_str()),
        ("uh", "huh") | ("mm", "hmm") | ("uh", "uh") | ("oh", "okay") | ("okay", "okay")
    )) {
        return false;
    }
    if words.len() == 1 {
        return matches!(
            words[0].as_str(),
            "stop" | "wait" | "no" | "cancel" | "hold"
        ) && !assistant.contains(&words[0]);
    }
    if words.len() < 2 {
        return false;
    }
    !is_verbatim_echo(words, assistant)
        && words.iter().filter(|word| assistant.contains(word)).count() * 4 < words.len() * 3
}

/// The single heard word that may be the start of a real interruption: a
/// word of four or more letters that is not a backchannel or in the reply.
pub(super) fn tentative_word<'a>(heard: &'a [String], reference: &[String]) -> Option<&'a str> {
    let [word] = heard else {
        return None;
    };
    let word_text = word.as_str();
    if word_text.len() < 4
        || !word_text.bytes().all(|byte| byte.is_ascii_alphabetic())
        || matches!(
            word_text,
            "yeah" | "okay" | "sure" | "right" | "correct" | "hello" | "hmmm" | "uhhh" | "ummm"
        )
        || reference.contains(word)
    {
        return None;
    }
    Some(word_text)
}

/// Classifies the words `heard` against the reply's `reference` words.
pub(super) fn classify_early_evidence(heard: &[String], reference: &[String]) -> EarlyEvidence {
    if heard.len() >= 3 && is_verbatim_echo(heard, reference) {
        EarlyEvidence::Echo
    } else if let [first, second] = heard {
        if first != second
            && !reference.contains(first)
            && !reference.contains(second)
            && is_strong_non_echo(heard, reference)
            && !matches!(
                (first.as_str(), second.as_str()),
                ("all", "right") | ("yeah", "sure") | ("yes", "sure") | ("oh", "right")
            )
        {
            EarlyEvidence::TentativeSpeech
        } else {
            EarlyEvidence::Pending
        }
    } else if is_strong_non_echo(heard, reference) {
        EarlyEvidence::Confirm
    } else {
        EarlyEvidence::Pending
    }
}

fn is_verbatim_echo(words: &[String], reference: &[String]) -> bool {
    reference.windows(words.len()).any(|part| part == words)
}

/// The lowercase ASCII words of `text`, without punctuation.
pub(super) fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classify(text: &str, generated: &str) -> EarlyEvidence {
        classify_early_evidence(&words(text), &words(generated))
    }

    #[test]
    fn cancellation_evidence_rejects_echo_and_backchannels() {
        assert!(!strong_non_echo("", "I am speaking"));
        assert!(!strong_non_echo("yeah", "I am speaking"));
        assert!(!strong_non_echo("pizza", "I am speaking"));
        assert!(!strong_non_echo("I am speaking", "I am speaking now"));
        assert!(!strong_non_echo("stop", "next stop is Paris"));
        assert!(strong_non_echo("stop", "I am speaking"));
        assert!(strong_non_echo("something different", "I am speaking"));
    }

    #[test]
    fn short_interruptions_clear_only_with_enough_evidence() {
        let reply = "The ferry is approaching the shore";
        assert_eq!(classify("Stop.", reply), EarlyEvidence::Confirm);
        assert_eq!(classify("uh huh", reply), EarlyEvidence::Pending);
        assert_eq!(
            classify("getting there", reply),
            EarlyEvidence::TentativeSpeech
        );
        assert!(strong_non_echo("getting there", reply));
        assert!(!strong_non_echo("mm-hmm", reply));
        assert_eq!(
            classify("stop", "This is the next stop"),
            EarlyEvidence::Pending
        );
    }

    #[test]
    fn only_a_verbatim_phrase_is_enough_to_release_an_early_hold_as_echo() {
        let reply = "The ferry is approaching the shore";
        assert_eq!(
            classify("Approaching the shore.", reply),
            EarlyEvidence::Echo
        );
        assert_eq!(classify("The shore.", reply), EarlyEvidence::Pending);
        assert_eq!(classify("The shore ferry.", reply), EarlyEvidence::Pending);
        assert!(strong_non_echo("Can you go back?", reply));
    }
}
