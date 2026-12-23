//! The service's configuration and the options each kind of session takes.

use std::path::PathBuf;

use crate::{Error, RecordingFormat, Result, SAMPLE_RATE};

/// Options for transcribing a recording.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecordingOptions {
    /// Keep the decoded audio as context for later synthesis.
    pub capture_context: bool,
    /// Report each segment's words with their timing.
    pub word_timestamps: bool,
    /// The recording's container format, or `None` to let ffmpeg detect it.
    pub format: Option<RecordingFormat>,
}

/// Options for a conversation session, which ends turns with Smart Turn.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConversationOptions {
    /// Report a preview transcript of a turn before it is final.
    pub turn_previews: bool,
    /// Keep each turn's audio as context for later synthesis.
    pub capture_context: bool,
    /// Report each segment's words with their timing.
    pub word_timestamps: bool,
}

/// Options for a streaming transcription session.
#[derive(Clone, Copy, Default)]
pub struct StreamingOptions {
    /// Report each segment's words with their timing.
    pub word_timestamps: bool,
    /// Keep each utterance's audio as context for later synthesis.
    pub capture_context: bool,
    /// Report partial transcripts of ongoing speech at this cadence.
    pub partials: Option<PartialCadence>,
}

/// How much trailing audio a partial transcript covers and how often one is
/// produced.
#[derive(Clone, Copy)]
pub struct PartialCadence {
    pub(crate) window_samples: u64,
    pub(crate) stride_samples: u64,
}

impl PartialCadence {
    /// A cadence of `window` ms of audio every `stride` ms; zero selects the
    /// defaults of 1500 and 700 ms. Both must be 250 to 10000 ms.
    pub fn from_milliseconds(window: u32, stride: u32) -> Result<Self> {
        let window = if window == 0 { 1500 } else { window };
        let stride = if stride == 0 { 700 } else { stride };
        if !(250..=10_000).contains(&window) || !(250..=10_000).contains(&stride) {
            return Err(Error::Configuration(
                "partial window and stride must be 250–10000 ms",
            ));
        }
        let samples = |ms| u64::from(ms) * u64::from(SAMPLE_RATE) / 1000;
        Ok(Self {
            window_samples: samples(window),
            stride_samples: samples(stride),
        })
    }
}

/// How much concurrent work the service admits.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Concurrent live, streaming and conversation sessions, 1 to 64.
    pub live_sessions: usize,
    /// Concurrent recording transcriptions, 1 to 16.
    pub recordings: usize,
    /// Largest recording upload in bytes; nonzero.
    pub recording_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            live_sessions: 8,
            recordings: 2,
            recording_bytes: 16 * 1024 * 1024 * 1024,
        }
    }
}

/// What the service needs to start.
#[derive(Clone)]
pub struct Config {
    /// The Parakeet CUDA worker executable.
    pub cuda_worker: PathBuf,
    /// The CUDA device index the worker runs on.
    pub cuda_device: u32,
    /// The directory holding the Parakeet model files.
    pub parakeet_directory: PathBuf,
    /// The Silero voice-activity model file.
    pub silero_model: PathBuf,
    /// The WAV file decoded once at startup to warm the worker up.
    pub cuda_warmup_wav: PathBuf,
    /// The service's admission limits.
    pub limits: Limits,
}
