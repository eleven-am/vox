#![forbid(unsafe_code)]

mod context_audio;
mod endpoint_calibration;
mod live;
mod parakeet;
mod recording;
mod scheduler;
mod smart_turn;
mod stitch;
mod turn_endpoint;
#[cfg(feature = "turn-replay")]
pub mod turn_replay;

use std::{fmt, fs::File, io, path::PathBuf, sync::Arc};

pub use context_audio::ContextAudio;
#[cfg(feature = "turn-replay")]
pub use live::collect_turn_audio;
pub use live::{
    EvidenceControl, EvidenceRequest, EvidenceSource, LiveEvent, LiveFormat, LiveInput, LiveOutput,
    LiveSession,
};
pub use parakeet::run_cuda_worker;
pub use recording::RecordingSummary;
pub use scheduler::Load;
pub use smart_turn::SmartTurn;
pub use smart_turn::COMPLETE_THRESHOLD as SMART_TURN_THRESHOLD;
pub use turn_endpoint::ENDPOINT_COMPLETION_THRESHOLD;

use parakeet::{CudaWorker, DecoderReadiness};
use scheduler::Scheduler;
use vox_runtime::{Gpu, GpuError};

pub const SAMPLE_RATE: u32 = 16_000;
pub const DEFAULT_LIVE_SILENCE_MS: u32 = 800;
pub const MAX_SPOKEN_PREFIX_SECONDS: u32 = 3;
const MAX_WINDOW_SAMPLES: usize = SAMPLE_RATE as usize * 15;

#[derive(Debug)]
pub enum Error {
    Configuration(&'static str),
    Busy,
    Closed,
    Cancelled,
    InvalidAudio(&'static str),
    RecordingDecode(io::Error),
    Resource(io::Error),
    WorkerInterrupted(String),
    Model(String),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(reason) => write!(formatter, "Invalid STT configuration: {reason}"),
            Self::Busy => formatter.write_str("STT is at capacity"),
            Self::Closed => formatter.write_str("STT service or session is closed"),
            Self::Cancelled => formatter.write_str("STT output consumer closed"),
            Self::InvalidAudio(reason) => write!(formatter, "Invalid audio: {reason}"),
            Self::RecordingDecode(error) => write!(formatter, "Recording decoder failed: {error}"),
            Self::Resource(error) => write!(formatter, "STT resource error: {error}"),
            Self::WorkerInterrupted(reason) => {
                write!(formatter, "STT worker interrupted: {reason}")
            }
            Self::Model(reason) => write!(formatter, "STT model error: {reason}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::RecordingDecode(error) | Self::Resource(error) => Some(error),
            _ => None,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

impl From<GpuError> for Error {
    fn from(error: GpuError) -> Self {
        match error {
            GpuError::Busy => Self::Busy,
            GpuError::Closed => Self::Closed,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TranscriptSegment {
    pub text: String,
    pub start_sample: u64,
    pub end_sample: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub live_sessions: usize,
    pub recordings: usize,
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

#[derive(Clone)]
pub struct Config {
    pub cuda_worker: PathBuf,
    pub cuda_device: u32,
    pub parakeet_directory: PathBuf,
    pub silero_model: PathBuf,
    pub cuda_warmup_wav: PathBuf,
    pub limits: Limits,
}

#[derive(Clone)]
pub struct Stt {
    scheduler: Arc<Scheduler>,
    live: Arc<live::Silero>,
    recording_byte_limit: u64,
    decoder_ready: DecoderReadiness,
}

impl Stt {
    pub fn start(config: Config) -> Result<Self> {
        let gpu = Gpu::start().map_err(Error::Resource)?;
        Self::start_on(gpu, config)
    }

    pub fn start_on(gpu: Gpu, config: Config) -> Result<Self> {
        if !(1..=64).contains(&config.limits.live_sessions)
            || !(1..=16).contains(&config.limits.recordings)
            || config.limits.recording_bytes == 0
        {
            return Err(Error::Configuration(
                "limits are outside their supported ranges",
            ));
        }
        let live = Arc::new(live::Silero::load(&config.silero_model)?);
        let recording_byte_limit = config.limits.recording_bytes;
        let limits = config.limits;
        let engine = gpu.prepare(vox_runtime::Engine::Recognition, async move {
            CudaWorker::start(&config).await
        })??;
        let decoder_ready = engine.readiness();
        Ok(Self {
            scheduler: Scheduler::start_with_readiness(
                gpu,
                limits,
                Some(decoder_ready.clone()),
                move |audio| engine.recognize(audio),
            ),
            live,
            recording_byte_limit,
            decoder_ready,
        })
    }

    pub fn load(&self) -> Load {
        self.scheduler.load()
    }

    pub fn is_ready(&self) -> bool {
        self.decoder_ready.is_ready() && self.load().available
    }

    pub fn shutdown(&self) {
        self.scheduler.close();
    }

    pub fn open_live(&self, format: LiveFormat) -> Result<LiveSession> {
        let admission = self.scheduler.admit(scheduler::Work::Live)?;
        LiveSession::new(admission, &self.live, format)
    }

    pub fn open_streaming(&self, format: LiveFormat) -> Result<LiveSession> {
        let admission = self.scheduler.admit(scheduler::Work::Live)?;
        LiveSession::streaming(admission, &self.live, format)
    }

    pub fn open_conversation(
        &self,
        format: LiveFormat,
        model: SmartTurn,
        turn_previews: bool,
        capture_context: bool,
    ) -> Result<LiveSession> {
        let admission = self.scheduler.admit(scheduler::Work::Live)?;
        LiveSession::conversation(
            admission,
            &self.live,
            format,
            model,
            turn_previews,
            capture_context,
        )
    }

    pub async fn transcribe_spoken_prefix(&self, audio: Vec<f32>) -> Result<String> {
        if audio.len() > (SAMPLE_RATE * MAX_SPOKEN_PREFIX_SECONDS) as usize {
            return Err(Error::InvalidAudio(
                "spoken-prefix window exceeds its limit",
            ));
        }
        let mut admission = self.scheduler.admit(scheduler::Work::SpokenPrefix)?;
        Ok(admission.decode(audio).await?.text)
    }

    pub async fn transcribe_recording(
        &self,
        file: File,
        capture_context: bool,
        emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<RecordingSummary> {
        let admission = self.scheduler.admit(scheduler::Work::Recording)?;
        let mut closed = admission.closed();
        tokio::select! {
            biased;
            result = recording::transcribe(admission, file, self.recording_byte_limit, capture_context, emit) => result,
            _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
        }
    }
}
