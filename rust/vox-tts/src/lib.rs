//! Speech synthesis for Vox: the [`Tts`] service around one engine adapter,
//! and the Kokoro and Chatterbox adapters that render speech on CUDA
//! workers.
//!
//! A caller writes text into a [`TextInput`] and reads [`Event`]s from the
//! matching [`Synthesis`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod chatterbox;
mod kokoro;
mod reference;
mod service;
mod text;

use std::{fmt, future::Future, io, sync::Arc};

pub use chatterbox::{Chatterbox, ChatterboxConfig, CHATTERBOX_MODEL};
pub use kokoro::{run_kokoro_worker, Kokoro, KokoroConfig, KOKORO_MODEL};
pub use reference::{decode_reference_wav, read_reference_wav, MAX_REFERENCE_BYTES};
pub use service::{Load, Synthesis, TextInput, Tts};
pub use text::narration_chunks;
pub use vox_runtime::cuda::reference::GenerationParams;

/// Why a synthesis request failed.
#[derive(Debug)]
pub enum Error {
    /// The service is at capacity for this kind of request.
    Busy,
    /// The service has shut down or lost its adapter.
    Closed,
    /// The caller closed the text input or event stream before completion.
    Cancelled,
    /// The request or its text is malformed or exceeds a limit.
    Invalid(&'static str),
    /// The adapter cannot serve this request, such as an unknown preset.
    Unsupported(&'static str),
    /// The engine refused this request's input; the worker keeps serving.
    ///
    /// Carries the worker's rejection reason unchanged.
    Rejected(String),
    /// The worker stopped mid-request; it may be restarted for the next one.
    WorkerInterrupted(String),
    /// The worker cannot be started; the service closes.
    WorkerUnavailable(String),
    /// The engine failed or returned invalid audio; the service closes.
    Model(String),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => formatter.write_str("TTS is at capacity"),
            Self::Closed => formatter.write_str("TTS is closed"),
            Self::Cancelled => formatter.write_str("TTS request was cancelled"),
            Self::Invalid(reason) => write!(formatter, "Invalid synthesis request: {reason}"),
            Self::Unsupported(reason) => {
                write!(formatter, "Unsupported synthesis request: {reason}")
            }
            Self::Rejected(reason) => {
                write!(formatter, "TTS engine rejected the request: {reason}")
            }
            Self::WorkerInterrupted(reason) => {
                write!(formatter, "TTS worker interrupted: {reason}")
            }
            Self::WorkerUnavailable(reason) => {
                write!(formatter, "TTS worker unavailable: {reason}")
            }
            Self::Model(reason) => write!(formatter, "TTS model error: {reason}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<vox_runtime::GpuError> for Error {
    fn from(error: vox_runtime::GpuError) -> Self {
        match error {
            vox_runtime::GpuError::Busy => Self::Busy,
            vox_runtime::GpuError::Closed => Self::Closed,
        }
    }
}

/// An I/O failure while running an engine or its worker is an engine
/// failure.
impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Model(error.to_string())
    }
}

/// A result whose error is [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// What a synthesis is for, which sets its admission limit and priority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Usage {
    /// A conversational reply: its opening is prioritized on the GPU and its
    /// spans are reported.
    Reply,
    /// Long-form narration rendered as background GPU work.
    Article,
}

/// The voice to synthesize in.
#[derive(Clone, Debug)]
pub enum Voice {
    /// The adapter's default voice.
    Default,
    /// One of the adapter's preset voices, by id.
    Preset(String),
    /// A voice cloned from a reference recording.
    Reference(ReferenceVoice),
}

/// A recording of the voice to clone.
#[derive(Clone, Debug)]
pub struct ReferenceVoice {
    /// Mono samples in `[-1.0, 1.0]`.
    pub samples: Arc<[f32]>,
    /// The samples' rate in Hz.
    pub sample_rate: u32,
}

/// A preset voice an engine offers.
#[derive(Clone, Debug)]
pub struct VoiceInfo {
    /// The id a [`Voice::Preset`] names it by.
    pub id: &'static str,
    /// Lowercase language tag of the voice, such as `en-gb` or `pt`.
    pub language: &'static str,
    /// The voice's gender, if the engine states one.
    pub gender: Option<&'static str>,
}

impl VoiceInfo {
    /// The language this voice speaks for a requested language tag, or `None`
    /// when the tag does not fit the voice.
    ///
    /// Tags are compared without regard to case or surrounding space. On an
    /// English voice an empty tag or `en` keeps generic English (`en`) and any
    /// other English tag, such as `en-us`, selects the voice's own dialect. A
    /// voice in another language speaks its own language for an empty tag and
    /// for that language with or without a region, such as `pt-br`.
    pub fn language_for(&self, requested: &str) -> Option<&'static str> {
        let requested = requested.trim().to_ascii_lowercase();
        let primary = requested.split('-').next().unwrap_or_default();
        if self.language.starts_with("en") {
            match requested.as_str() {
                "" | "en" => Some("en"),
                _ if primary == "en" => Some(self.language),
                _ => None,
            }
        } else if requested.is_empty() || requested == self.language || primary == self.language {
            Some(self.language)
        } else {
            None
        }
    }
}

/// What an adapter can synthesize.
#[derive(Clone, Debug)]
pub struct Capabilities {
    /// The model's name.
    pub model: &'static str,
    /// The sample rate, in Hz, of the audio it produces.
    pub sample_rate: u32,
    /// Its preset voices.
    pub presets: &'static [VoiceInfo],
    /// The preset [`Voice::Default`] selects, if it has one.
    pub default_voice: Option<&'static str>,
    /// Whether it clones [`Voice::Reference`] voices.
    pub reference_voice: bool,
}

/// How to synthesize one stream of text.
#[derive(Clone, Debug)]
pub struct Request {
    /// What the synthesis is for.
    pub usage: Usage,
    /// The voice to speak in.
    pub voice: Voice,
    /// The speaking rate, 0.5 to 2.0.
    pub speed: f32,
    /// The language tag to speak, or `None` for the voice's own.
    pub language: Option<String>,
    /// Speech-token generation settings; only Chatterbox accepts overrides.
    pub generation: GenerationParams,
}

/// Synthesized mono audio.
#[derive(Debug)]
pub struct Pcm {
    /// Samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// The samples' rate in Hz.
    pub sample_rate: u32,
}

impl Pcm {
    /// Whether engine output `samples` is usable audio: nonempty, within
    /// `max_samples`, finite and audible.
    pub(crate) fn valid_samples(samples: &[f32], max_samples: usize) -> bool {
        !samples.is_empty()
            && samples.len() <= max_samples
            && samples.iter().all(|sample| sample.is_finite())
            && samples.iter().any(|sample| sample.abs() > 0.0001)
    }
}

/// What a synthesis reports, in order.
#[derive(Debug)]
pub enum Event {
    /// A reply starts rendering this span of its text.
    SpanStarted {
        /// The span's text.
        text: String,
    },
    /// The next block of audio.
    Audio(Pcm),
    /// A reply's current span ends at this sample, counted from the start of
    /// the synthesis. Sent before the span's last audio.
    SpanSized {
        /// The sample just past the span's audio.
        through_sample: u64,
    },
    /// The synthesis finished after this many samples.
    Completed {
        /// The total samples produced.
        samples: u64,
    },
}

/// Retains an unpublished article piece until the adapter returns complete audio.
pub struct ArticleRecovery<T> {
    ready: tokio::sync::watch::Receiver<bool>,
    retain: fn(&T) -> T,
}

/// An engine adapter the [`Tts`] service drives.
pub trait Synthesizer: Send + Sync + 'static {
    /// One piece of text made ready for the engine.
    type Prepared: Send + 'static;

    /// What the adapter can synthesize.
    fn capabilities(&self) -> Capabilities;

    /// Checks the adapter-specific parts of `request` before it is admitted.
    fn validate(&self, request: &Request) -> Result<()>;

    /// Turns one chunk of `text` into the pieces to render, off the GPU lane.
    /// No pieces means the chunk has nothing to speak.
    fn prepare(
        &self,
        text: String,
        request: Arc<Request>,
    ) -> impl Future<Output = Result<Vec<Self::Prepared>>> + Send;

    /// Supplies a restart signal for adapters that can replay an interrupted article piece.
    fn article_recovery(&self) -> Option<ArticleRecovery<Self::Prepared>> {
        None
    }

    /// Renders one prepared piece on the GPU lane.
    fn synthesize(&self, chunk: Self::Prepared) -> impl Future<Output = Result<Pcm>> + Send;
}
