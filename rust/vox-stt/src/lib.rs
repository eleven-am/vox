//! Speech recognition for Vox: live, streaming and conversation sessions and
//! recording transcription, decoded by Parakeet on a CUDA worker.
//!
//! [`Stt`] is the service. Its sessions segment speech with Silero voice
//! activity detection, and conversations end turns with [`SmartTurn`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod config;
mod context_audio;
mod endpoint_calibration;
mod error;
mod live;
mod parakeet;
mod pcm;
mod recording;
mod recording_stream;
mod scheduler;
mod service;
mod smart_turn;
mod stitch;
mod transcript;
mod turn_endpoint;
#[cfg(feature = "turn-replay")]
pub mod turn_replay;
mod wav_header;

pub use config::{
    Config, ConversationOptions, Limits, PartialCadence, RecordingOptions, StreamingOptions,
};
pub use context_audio::{ContextAudio, RecordingContextAudio};
pub use error::{Error, Result};
#[cfg(feature = "turn-replay")]
pub use live::collect_turn_audio;
pub use live::{
    EvidenceControl, EvidenceRequest, EvidenceSource, LiveEvent, LiveFormat, LiveInput, LiveOutput,
    LiveSession,
};
pub use parakeet::run_cuda_worker;
pub use recording::{decode_audio_chunk, RecordingFormat, RecordingSummary};
pub use recording_stream::{
    RecordingProgress, RecordingStream, RecordingStreamFormat, MAX_RECORDING_STREAM_FRAME_BYTES,
};
pub use scheduler::Load;
pub use service::Stt;
pub use smart_turn::SmartTurn;
pub use smart_turn::COMPLETE_THRESHOLD as SMART_TURN_THRESHOLD;
pub use transcript::{TranscriptSegment, TranscriptWord};
pub use turn_endpoint::ENDPOINT_COMPLETION_THRESHOLD;
pub use wav_header::complete_wav_sizes;

/// The sample rate, in Hz, of all audio the service works with.
pub const SAMPLE_RATE: u32 = 16_000;
/// The default silence, in milliseconds, that ends a live utterance.
pub const DEFAULT_LIVE_SILENCE_MS: u32 = 800;
/// The longest audio, in seconds, [`Stt::transcribe_spoken_prefix`] accepts.
pub const MAX_SPOKEN_PREFIX_SECONDS: u32 = 3;
/// The largest encoded live-audio packet, in bytes.
pub const MAX_LIVE_ENCODED_BYTES: usize = 512 * 1024;
const MAX_WINDOW_SAMPLES: usize = SAMPLE_RATE as usize * 15;
