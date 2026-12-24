//! What the speech-context models observe in each analysis window, before
//! reduction into labelled spans.

/// SenseVoice's tags for one speaker window of a turn or recording.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpeakerWindow {
    /// Window start, in milliseconds from the start of the analysed audio.
    pub start_ms: u64,
    /// Window end, in milliseconds; always after `start_ms`.
    pub end_ms: u64,
    /// The raw emotion tag, such as `HAPPY` or `EMO_UNKNOWN`.
    pub emotion: String,
    /// The raw audio-event tag, such as `Laughter` or `Speech`.
    pub event: String,
}

/// One AudioSet class the sound tagger can score.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SoundClass {
    /// The AudioSet ontology ID (MID), such as `/m/09x0r`.
    pub id: String,
    /// The class's display name.
    pub label: String,
    /// Ontology IDs of every ancestor of this class, root first, nearest parent last.
    pub ancestor_ids: Vec<String>,
}

/// One sound-tagging window: a probability per catalogue class.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SoundFrame {
    /// Window start, in milliseconds from the start of the analysed audio.
    pub start_ms: u64,
    /// Window end, in milliseconds; always after `start_ms`.
    pub end_ms: u64,
    /// One score in `0.0..=1.0` per class, in catalogue order.
    pub scores: Vec<f32>,
}

/// Everything the sound tagger observed in the analysed audio.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SoundObservations {
    /// The classes, indexed the same way as every frame's scores.
    pub classes: Vec<SoundClass>,
    /// The windows, in time order.
    pub frames: Vec<SoundFrame>,
}
