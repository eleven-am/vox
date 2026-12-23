//! Opening a live session: validating its input format and starting its worker.

use tokio::{
    runtime::Handle,
    sync::{mpsc, watch},
};

use super::{
    audio::LiveAudio,
    io::{LiveInput, LiveOutput},
    mode::LiveMode,
    silero::Silero,
    worker,
};
#[cfg(feature = "turn-replay")]
use crate::turn_replay::Trace;
use crate::{
    pcm::PcmNormalizer, scheduler::Admission, turn_endpoint::TurnEndpoint, ConversationOptions,
    Error, Result, SmartTurn, StreamingOptions,
};

const INPUT_FRAMES: usize = 4;
const OUTPUT_SEGMENTS: usize = 4;

/// The PCM format a session's `send_pcm16` packets use.
#[derive(Clone, Copy, Debug)]
pub struct LiveFormat {
    /// Samples per second per channel, 8–48 kHz.
    pub sample_rate: u32,
    /// Interleaved channels, mono or stereo.
    pub channels: u8,
}

impl LiveFormat {
    /// Builds the normalizer to 16 kHz mono audio for this format.
    ///
    /// Fails with [`Error::InvalidAudio`] outside 8–48 kHz mono or stereo.
    pub(super) fn normalizer(self) -> Result<PcmNormalizer> {
        if !(8_000..=48_000).contains(&self.sample_rate) || !(1..=2).contains(&self.channels) {
            return Err(Error::InvalidAudio(
                "expected mono or stereo PCM at 8–48 kHz",
            ));
        }
        PcmNormalizer::new(self.sample_rate, self.channels as usize)
    }
}

/// A running live session: audio goes into `input`, events come out of `output`.
///
/// Dropping either half stops the session's worker.
pub struct LiveSession {
    /// Accepts the caller's audio.
    pub input: LiveInput,
    /// Yields the session's events.
    pub output: LiveOutput,
}

impl LiveSession {
    /// Opens a session that publishes only final transcripts.
    pub(crate) fn new(admission: Admission, silero: &Silero, format: LiveFormat) -> Result<Self> {
        Self::start(admission, silero, format, LiveMode::default())
    }

    /// Opens a streaming session that also publishes speech boundaries and,
    /// when configured, partials and context audio.
    pub(crate) fn streaming(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        options: StreamingOptions,
    ) -> Result<Self> {
        Self::start(
            admission,
            silero,
            format,
            LiveMode {
                conversation_events: true,
                word_timestamps: options.word_timestamps,
                capture_context: options.capture_context,
                partials: options.partials,
                ..LiveMode::default()
            },
        )
    }

    /// Opens a conversation session whose turns are ended by the smart-turn model.
    pub(crate) fn conversation(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        model: SmartTurn,
        options: ConversationOptions,
    ) -> Result<Self> {
        Self::start(
            admission,
            silero,
            format,
            LiveMode {
                endpoint: Some(TurnEndpoint::new(model)),
                conversation_events: true,
                turn_previews: options.turn_previews,
                capture_context: options.capture_context,
                word_timestamps: options.word_timestamps,
                ..LiveMode::default()
            },
        )
    }

    /// Opens a conversation session that records its turn decisions in `trace`.
    #[cfg(feature = "turn-replay")]
    pub(crate) fn with_replay(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        model: SmartTurn,
        trace: Trace,
        collect: bool,
    ) -> Result<Self> {
        Self::start(
            admission,
            silero,
            format,
            LiveMode {
                endpoint: Some(TurnEndpoint::new(model)),
                trace: Some(trace),
                collect,
                turn_previews: true,
                ..LiveMode::default()
            },
        )
    }

    fn start(
        admission: Admission,
        silero: &Silero,
        format: LiveFormat,
        mode: LiveMode,
    ) -> Result<Self> {
        let runtime = Handle::try_current()
            .map_err(|_| Error::Configuration("live STT needs a Tokio runtime"))?;
        let audio = LiveAudio::new(format)?;
        let (samples, frames) = mpsc::channel(INPUT_FRAMES);
        let (transcripts, segments) = mpsc::channel(OUTPUT_SEGMENTS);
        let (evidence, evidence_requests) = watch::channel(None);
        let slot = admission.hold_slot();
        let silero = silero.clone();
        let worker = runtime.spawn(worker::run(
            admission,
            audio,
            silero,
            frames,
            transcripts,
            mode,
            evidence_requests,
        ));
        Ok(Self {
            input: LiveInput::new(samples, worker.abort_handle(), format, evidence, slot),
            output: LiveOutput::new(segments, worker),
        })
    }
}
