//! The speech-recognition service and the sessions it opens.

use std::{fs::File, sync::Arc};

use vox_runtime::{cuda::ResidentWorker, cuda::WorkerPresence, Gpu};

use crate::{
    live,
    parakeet::{CudaWorker, DecoderReadiness},
    recording,
    scheduler::{self, Scheduler},
    Config, ConversationOptions, Error, LiveFormat, LiveSession, Load, RecordingOptions,
    RecordingStream, RecordingStreamFormat, RecordingSummary, Result, SmartTurn, StreamingOptions,
    TranscriptSegment, MAX_SPOKEN_PREFIX_SECONDS, SAMPLE_RATE,
};

/// The speech-recognition service: one Parakeet CUDA worker on the shared
/// GPU lane, with admission limits per kind of work. Clones share it.
#[derive(Clone)]
pub struct Stt {
    scheduler: Arc<Scheduler>,
    silero: Arc<live::Silero>,
    recording_byte_limit: u64,
    decoder_ready: DecoderReadiness,
    worker_presence: WorkerPresence,
}

impl Stt {
    /// Starts the service on a GPU lane of its own.
    pub fn start(config: Config) -> Result<Self> {
        let gpu = Gpu::start().map_err(Error::Resource)?;
        Self::start_on(gpu, config)
    }

    /// Starts the service on a shared GPU lane, loading Silero and starting
    /// the CUDA worker. Fails if a limit is out of range or a model or the
    /// worker fails to start.
    pub fn start_on(gpu: Gpu, config: Config) -> Result<Self> {
        if !(1..=64).contains(&config.limits.live_sessions)
            || !(1..=16).contains(&config.limits.recordings)
            || config.limits.recording_bytes == 0
        {
            return Err(Error::Configuration(
                "limits are outside their supported ranges",
            ));
        }
        let silero = Arc::new(live::Silero::load(&config.silero_model)?);
        let recording_byte_limit = config.limits.recording_bytes;
        let limits = config.limits;
        let engine = gpu.prepare(vox_runtime::Engine::Recognition, async move {
            CudaWorker::start(&config).await
        })??;
        let decoder_ready = engine.readiness();
        let worker_presence = engine.presence();
        Ok(Self {
            scheduler: Scheduler::start_with_readiness(
                gpu,
                limits,
                Some(decoder_ready.clone()),
                move |audio, attempt| engine.recognize(audio, attempt),
            ),
            silero,
            recording_byte_limit,
            decoder_ready,
            worker_presence,
        })
    }

    /// The service's current load.
    pub fn load(&self) -> Load {
        self.scheduler.load()
    }

    /// Whether the worker is ready and the service accepts work.
    pub fn is_ready(&self) -> bool {
        self.decoder_ready.is_ready() && self.load().available
    }

    /// The CUDA worker process, if one is running, optionally with its
    /// memory use.
    pub fn resident_worker(&self, include_rss: bool) -> Option<ResidentWorker> {
        self.worker_presence.snapshot(include_rss)
    }

    /// Stops admitting work and closes open sessions.
    pub fn shutdown(&self) {
        self.scheduler.close();
    }

    /// Opens a live session that reports each utterance after a silence.
    pub fn open_live(&self, format: LiveFormat) -> Result<LiveSession> {
        let admission = self.scheduler.admit(scheduler::Work::Live)?;
        LiveSession::new(admission, &self.silero, format)
    }

    /// Opens a streaming session with optional partial transcripts.
    pub fn open_streaming(
        &self,
        format: LiveFormat,
        options: StreamingOptions,
    ) -> Result<LiveSession> {
        let admission = self.scheduler.admit(scheduler::Work::Live)?;
        LiveSession::streaming(admission, &self.silero, format, options)
    }

    /// Opens a conversation session that ends turns with `model`.
    pub fn open_conversation(
        &self,
        format: LiveFormat,
        model: SmartTurn,
        options: ConversationOptions,
    ) -> Result<LiveSession> {
        let admission = self.scheduler.admit(scheduler::Work::Live)?;
        LiveSession::conversation(admission, &self.silero, format, model, options)
    }

    /// Opens a conversation session whose pauses are recorded in `trace`, for
    /// endpoint replay collection.
    #[cfg(feature = "turn-replay")]
    pub(crate) fn open_replay(
        &self,
        format: LiveFormat,
        model: SmartTurn,
        trace: crate::turn_replay::Trace,
    ) -> Result<LiveSession> {
        let admission = self.scheduler.admit(scheduler::Work::Live)?;
        LiveSession::with_replay(admission, &self.silero, format, model, trace, false)
    }

    /// Transcribes at most three seconds of 16 kHz audio at spoken-prefix
    /// priority.
    pub async fn transcribe_spoken_prefix(&self, audio: Vec<f32>) -> Result<String> {
        if audio.len() > (SAMPLE_RATE * MAX_SPOKEN_PREFIX_SECONDS) as usize {
            return Err(Error::InvalidAudio(
                "spoken-prefix window exceeds its limit",
            ));
        }
        let mut admission = self.scheduler.admit(scheduler::Work::SpokenPrefix)?;
        Ok(admission.decode(audio).await?.text)
    }

    /// Transcribes a recording file, passing each segment to `emit`. A WAV
    /// header declaring an unknown length is completed in place, so `file`
    /// must be open for writing.
    pub async fn transcribe_recording(
        &self,
        file: File,
        capture_context: bool,
        emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<RecordingSummary> {
        self.transcribe_recording_with_options(
            file,
            RecordingOptions {
                capture_context,
                ..Default::default()
            },
            emit,
        )
        .await
    }

    /// Transcribes a recording file with `options`, passing each segment to
    /// `emit`. A WAV header declaring an unknown length is completed in place,
    /// so `file` must be open for writing. Fails with [`Error::Closed`] if the
    /// service shuts down first.
    pub async fn transcribe_recording_with_options(
        &self,
        file: File,
        options: RecordingOptions,
        emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<RecordingSummary> {
        let job = self.recording_job(self.recording_byte_limit, options)?;
        let mut closed = job.admission.closed();
        tokio::select! {
            biased;
            result = recording::transcribe(job, file, emit) => result,
            _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
        }
    }

    /// Opens a recording uploaded in frames, transcribed in `chunk_ms` chunks
    /// overlapping by `overlap_ms`. The upload is capped at the smaller of
    /// `byte_limit` and the configured recording limit.
    pub fn open_recording_stream(
        &self,
        format: RecordingStreamFormat,
        chunk_ms: u32,
        overlap_ms: u32,
        byte_limit: u64,
        options: RecordingOptions,
    ) -> Result<RecordingStream> {
        RecordingStream::new(
            self.recording_job(byte_limit, options)?,
            format,
            chunk_ms,
            overlap_ms,
        )
    }

    fn recording_job(
        &self,
        byte_limit: u64,
        options: RecordingOptions,
    ) -> Result<recording::RecordingJob> {
        Ok(recording::RecordingJob {
            admission: self.scheduler.admit(scheduler::Work::Recording)?,
            silero: Arc::clone(&self.silero),
            byte_limit: self.recording_byte_limit.min(byte_limit),
            options,
        })
    }
}
