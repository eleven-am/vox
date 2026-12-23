//! Transcripts as the service reports them.

/// A stretch of transcribed speech with its position in the session's
/// 16 kHz audio.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TranscriptSegment {
    /// The transcribed text.
    pub text: String,
    /// The first sample of the segment.
    pub start_sample: u64,
    /// The sample just past the segment.
    pub end_sample: u64,
    /// The segment's words with their timing, when word timestamps were
    /// requested.
    pub words: Vec<TranscriptWord>,
}

/// One transcribed word and its position in the session's 16 kHz audio.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TranscriptWord {
    /// The word.
    pub text: String,
    /// The word's first sample.
    pub start_sample: u64,
    /// The sample just past the word.
    pub end_sample: u64,
}
