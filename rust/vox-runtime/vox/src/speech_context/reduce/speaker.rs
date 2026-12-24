//! Emotion and vocal spans from SenseVoice's per-window tags.

use super::{spans, ReductionError};
use crate::speech_context::{context::Span, observations::SpeakerWindow};

/// The emotion and vocal spans of `windows`; tags outside the supported
/// taxonomies, such as `EMO_UNKNOWN` or `Speech`, produce no span.
pub(super) fn reduce(windows: &[SpeakerWindow]) -> Result<(Vec<Span>, Vec<Span>), ReductionError> {
    if windows
        .windows(2)
        .any(|pair| pair[1].start_ms < pair[0].start_ms)
    {
        return Err(ReductionError::SpeakerWindowsOutOfOrder);
    }
    if let Some(window) = windows
        .iter()
        .position(|window| window.end_ms <= window.start_ms)
    {
        return Err(ReductionError::SpeakerWindowWithoutDuration { window });
    }
    let mut emotions = Vec::new();
    let mut vocal = Vec::new();
    for window in windows {
        if let Some(label) = emotion_label(&window.emotion) {
            emotions.push(spans::span(label, window.start_ms, window.end_ms, None));
        }
        if let Some(label) = vocal_label(&window.event) {
            vocal.push(spans::span(label, window.start_ms, window.end_ms, None));
        }
    }
    Ok((spans::merge(emotions), spans::merge(vocal)))
}

fn emotion_label(tag: &str) -> Option<&'static str> {
    match tag_name(tag).to_uppercase().as_str() {
        "HAPPY" => Some("happy"),
        "SAD" => Some("sad"),
        "ANGRY" => Some("angry"),
        "NEUTRAL" => Some("neutral"),
        "FEARFUL" => Some("fearful"),
        "DISGUSTED" => Some("disgusted"),
        "SURPRISED" => Some("surprised"),
        _ => None,
    }
}

fn vocal_label(tag: &str) -> Option<&'static str> {
    match tag_name(tag).to_uppercase().as_str() {
        "LAUGHTER" => Some("laughter"),
        "CRY" | "CRYING" => Some("crying"),
        "SNEEZE" => Some("sneezing"),
        "COUGH" => Some("coughing"),
        "BREATH" => Some("breathing"),
        _ => None,
    }
}

fn tag_name(tag: &str) -> &str {
    tag.strip_prefix("<|")
        .and_then(|tag| tag.strip_suffix("|>"))
        .unwrap_or(tag)
}
