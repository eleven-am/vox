#![forbid(unsafe_code)]

mod chatterbox;
mod kokoro;
mod reference;
mod service;
mod text;
mod worker_support;

use std::{fmt, future::Future, sync::Arc};

pub use chatterbox::{Chatterbox, ChatterboxConfig, CHATTERBOX_MODEL};
pub use kokoro::{run_kokoro_worker, Kokoro, KokoroConfig, KOKORO_MODEL};
pub use reference::{decode_reference_wav, read_reference_wav, MAX_REFERENCE_BYTES};
pub use service::{Load, Synthesis, TextInput, Tts};
pub use text::narration_chunks;
pub use vox_runtime::cuda::reference::GenerationParams;

#[derive(Debug)]
pub enum Error {
    Busy,
    Closed,
    Cancelled,
    Invalid(&'static str),
    Unsupported(&'static str),
    /// The engine refused this request's input; the worker keeps serving.
    ///
    /// Carries the worker's rejection reason unchanged.
    Rejected(String),
    WorkerInterrupted(String),
    WorkerUnavailable(String),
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

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Usage {
    Reply,
    Article,
}

#[derive(Clone, Debug)]
pub enum Voice {
    Default,
    Preset(String),
    Reference(ReferenceVoice),
}

#[derive(Clone, Debug)]
pub struct ReferenceVoice {
    pub samples: Arc<[f32]>,
    pub sample_rate: u32,
}

/// A preset voice an engine offers.
#[derive(Clone, Debug)]
pub struct VoiceInfo {
    pub id: &'static str,
    /// Lowercase language tag of the voice, such as `en-gb` or `pt`.
    pub language: &'static str,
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

#[derive(Clone, Debug)]
pub struct Capabilities {
    pub model: &'static str,
    pub sample_rate: u32,
    pub presets: &'static [VoiceInfo],
    pub default_voice: Option<&'static str>,
    pub reference_voice: bool,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub usage: Usage,
    pub voice: Voice,
    pub speed: f32,
    pub language: Option<String>,
    /// Speech-token generation settings; only Chatterbox accepts overrides.
    pub generation: GenerationParams,
}

#[derive(Debug)]
pub struct Pcm {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

#[derive(Debug)]
pub enum Event {
    SpanStarted { text: String },
    Audio(Pcm),
    SpanSized { through_sample: u64 },
    Completed { samples: u64 },
}

pub trait Synthesizer: Send + Sync + 'static {
    type Prepared: Send + 'static;

    fn capabilities(&self) -> Capabilities;

    fn validate(&self, request: &Request) -> Result<()>;

    fn prepare(
        &self,
        text: String,
        request: Arc<Request>,
    ) -> impl Future<Output = Result<Vec<Self::Prepared>>> + Send;

    fn synthesize(&self, chunk: Self::Prepared) -> impl Future<Output = Result<Pcm>> + Send;
}
