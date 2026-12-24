#![forbid(unsafe_code)]

mod annotation;
mod auth;
mod conversation;
pub mod grpc;
pub mod http;
pub mod logging;
mod models;
pub mod rtc;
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

pub struct Vox {
    pub stt: Stt,
    tts: SynthesisModels,
    catalog: models::Catalog,
    cuda_device: u32,
    memory_probe: tokio::sync::Mutex<()>,
    speech_context: Option<std::sync::Arc<speech_context::Analyzer>>,
    annotation: Option<std::sync::Arc<annotation::Analyzer>>,
    trace_interruptions: bool,
}

pub struct ChatterboxVoice {
    pub config: ChatterboxConfig,
    pub reference: Option<ReferenceVoice>,
}

#[derive(Debug)]
pub enum StartError {
    Runtime(std::io::Error),
    Recognition(vox_stt::Error),
    Kokoro(vox_tts::Error),
    Chatterbox(vox_tts::Error),
    Assets(std::io::Error),
    Voices(std::io::Error),
    MissingChatterbox,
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
    pub fn start(
        stt: vox_stt::Config,
        kokoro: KokoroConfig,
        chatterbox: Option<ChatterboxVoice>,
    ) -> Result<Self, StartError> {
        Self::start_with_voice_storage(stt, kokoro, chatterbox, None)
    }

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

    pub fn kokoro(&self) -> &Tts<Kokoro> {
        self.tts.kokoro()
    }

    pub async fn configure_speech_context(
        &mut self,
        python: std::path::PathBuf,
        bridge: std::path::PathBuf,
    ) -> std::io::Result<()> {
        self.speech_context = Some(speech_context::Analyzer::start(python, bridge).await?);
        Ok(())
    }

    pub async fn shutdown(&self) {
        self.tts.shutdown();
        self.stt.shutdown();
        if let Some(analyzer) = &self.speech_context {
            analyzer.shutdown().await;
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

    pub async fn configure_annotation(
        &mut self,
        python: std::path::PathBuf,
        script: std::path::PathBuf,
    ) -> std::io::Result<()> {
        self.annotation = Some(annotation::Analyzer::start(python, script).await?);
        Ok(())
    }
}
