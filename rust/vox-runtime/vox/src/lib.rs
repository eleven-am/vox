//! The Vox speech server: Parakeet recognition, Kokoro and Chatterbox
//! synthesis, live conversations and saved voices, served over HTTP, gRPC
//! and WebRTC.

#![forbid(unsafe_code)]

/// Who may call Vox: ISIS identities, scopes, stream deadlines and socket
/// tickets.
pub mod access;
mod annotation;
mod conversation;
/// The gRPC services and their server.
pub mod grpc;
/// The HTTP and WebSocket API.
pub mod http;
/// Process-wide log output.
pub mod logging;
mod models;
pub mod rtc;
/// Graceful shutdown on termination signals.
pub mod shutdown;
mod speech;
mod speech_context;
mod streaming;
mod synthesis;
mod system;
mod voices;

use std::{fmt, path::Path};

use vox_runtime::Gpu;
use vox_stt::Stt;
use vox_tts::{Chatterbox, ChatterboxConfig, Kokoro, KokoroConfig, ReferenceVoice, Tts};

use synthesis::SynthesisModels;
pub use voices::import_python_voices;

/// Whether a turn detector name is one a conversation may request: Smart Turn
/// or one of Python Vox's LiveKit names, which Smart Turn serves.
pub fn is_turn_detector(name: &str) -> bool {
    conversation::is_turn_detector(name)
}

/// The running speech engine: the loaded models, the model catalog, saved
/// voices and the optional Python analyzers, shared by every transport.
pub struct Vox {
    /// Parakeet speech recognition.
    pub stt: Stt,
    tts: SynthesisModels,
    catalog: models::Catalog,
    cuda_device: u32,
    memory_probe: tokio::sync::Mutex<()>,
    speech_context: Option<std::sync::Arc<speech_context::Analyzer>>,
    annotation: Option<std::sync::Arc<annotation::Analyzer>>,
    trace_interruptions: bool,
}

/// Chatterbox's worker settings and its default reference voice.
pub struct ChatterboxVoice {
    /// Worker, model directory, device, idle unload and memory headroom.
    pub config: ChatterboxConfig,
    /// The voice used when a request names no saved voice.
    pub reference: Option<ReferenceVoice>,
}

/// Why [`Vox`] could not start.
#[derive(Debug)]
pub enum StartError {
    /// The GPU runtime failed to start.
    Runtime(std::io::Error),
    /// Parakeet failed to start.
    Recognition(vox_stt::Error),
    /// Kokoro failed to start.
    Kokoro(vox_tts::Error),
    /// Chatterbox's configuration was rejected.
    Chatterbox(vox_tts::Error),
    /// A model's asset files are missing or unreadable.
    Assets(std::io::Error),
    /// The saved-voice store could not be opened.
    Voices(std::io::Error),
    /// Voice storage was requested without Chatterbox.
    MissingChatterbox,
    /// The models were configured on different CUDA devices.
    DeviceMismatch,
}

impl fmt::Display for StartError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(error) => write!(formatter, "GPU runtime: {error}"),
            Self::Recognition(error) => write!(formatter, "Parakeet startup: {error}"),
            Self::Kokoro(error) => write!(formatter, "Kokoro startup: {error}"),
            Self::Chatterbox(error) => write!(formatter, "Chatterbox configuration: {error}"),
            Self::Assets(error) => write!(formatter, "Model assets: {error}"),
            Self::Voices(error) => write!(formatter, "Voice storage: {error}"),
            Self::MissingChatterbox => formatter.write_str("Voice storage requires Chatterbox"),
            Self::DeviceMismatch => {
                formatter.write_str("all Vox CUDA models must use the same device")
            }
        }
    }
}

impl std::error::Error for StartError {}

impl Vox {
    /// Starts the models without voice storage; see
    /// [`Vox::start_with_voice_storage`].
    pub fn start(
        stt: vox_stt::Config,
        kokoro: KokoroConfig,
        chatterbox: Option<ChatterboxVoice>,
    ) -> Result<Self, StartError> {
        Self::start_with_voice_storage(stt, kokoro, chatterbox, None)
    }

    /// Checks the models' assets, opens the saved-voice store in
    /// `voice_directory` when given, and starts Parakeet, Kokoro and, when
    /// configured, Chatterbox on one GPU runtime. Fails with a [`StartError`]
    /// naming the part that could not start; voice storage requires
    /// Chatterbox, and every model must use the same CUDA device.
    pub fn start_with_voice_storage(
        stt: vox_stt::Config,
        kokoro: KokoroConfig,
        chatterbox: Option<ChatterboxVoice>,
        voice_directory: Option<&Path>,
    ) -> Result<Self, StartError> {
        if voice_directory.is_some() && chatterbox.is_none() {
            return Err(StartError::MissingChatterbox);
        }
        if stt.cuda_device != kokoro.cuda_device
            || chatterbox
                .as_ref()
                .is_some_and(|voice| voice.config.cuda_device != stt.cuda_device)
        {
            return Err(StartError::DeviceMismatch);
        }
        let cuda_device = stt.cuda_device;
        let catalog = models::Catalog::from_configuration(
            &stt.parakeet_directory,
            &kokoro.model_directory,
            chatterbox
                .as_ref()
                .map(|voice| voice.config.model_directory.as_path()),
        )
        .map_err(StartError::Assets)?;
        let voices = voice_directory
            .map(voices::Store::open)
            .transpose()
            .map_err(StartError::Voices)?;
        let gpu = Gpu::start().map_err(StartError::Runtime)?;
        let chatterbox = chatterbox
            .map(|voice| {
                let adapter = Chatterbox::new(voice.config)?;
                let tts = Tts::new(gpu.clone(), adapter)?;
                Ok::<_, vox_tts::Error>((tts, voice.reference))
            })
            .transpose()
            .map_err(StartError::Chatterbox)?;
        let stt = Stt::start_on(gpu.clone(), stt).map_err(StartError::Recognition)?;
        let kokoro = Tts::start_on(gpu, kokoro).map_err(StartError::Kokoro)?;
        Ok(Self {
            stt,
            tts: SynthesisModels::new(kokoro, chatterbox, voices),
            catalog,
            cuda_device,
            memory_probe: tokio::sync::Mutex::new(()),
            speech_context: None,
            annotation: None,
            trace_interruptions: false,
        })
    }

    /// The Kokoro synthesis model.
    pub fn kokoro(&self) -> &Tts<Kokoro> {
        self.tts.kokoro()
    }

    /// Loads the speech-context models from `directory` and starts analysing
    /// turns and recordings with them. Fails when a model file is missing or
    /// unusable.
    pub async fn configure_speech_context(
        &mut self,
        directory: &std::path::Path,
    ) -> std::io::Result<()> {
        self.speech_context = Some(speech_context::Analyzer::start(directory).await?);
        Ok(())
    }

    /// Stops the models and cancels the speech-context analysis in flight; the
    /// annotation analyzer is awaited until it exits.
    pub async fn shutdown(&self) {
        self.tts.shutdown();
        self.stt.shutdown();
        if let Some(analyzer) = &self.speech_context {
            analyzer.shutdown();
        }
        if let Some(analyzer) = &self.annotation {
            analyzer.shutdown().await;
        }
    }

    /// Logs the evidence each conversation interruption candidate is decided
    /// on, with the candidate's age and remaining hold.
    pub fn trace_interruptions(&mut self) {
        self.trace_interruptions = true;
    }

    /// Starts the Python annotation analyzer, running `script` with `python`.
    /// Fails when the analyzer process cannot start.
    pub async fn configure_annotation(
        &mut self,
        python: std::path::PathBuf,
        script: std::path::PathBuf,
    ) -> std::io::Result<()> {
        self.annotation = Some(annotation::Analyzer::start(python, script).await?);
        Ok(())
    }
}
