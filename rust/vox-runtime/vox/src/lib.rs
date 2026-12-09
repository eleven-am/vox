#![forbid(unsafe_code)]

mod conversation;
pub mod grpc;
mod synthesis;

use std::fmt;

use vox_runtime::Gpu;
use vox_stt::Stt;
use vox_tts::{Kokoro, KokoroConfig, Pocket, PocketConfig, ReferenceVoice, Tts};

use synthesis::SynthesisModels;

pub struct Vox {
    pub stt: Stt,
    tts: SynthesisModels,
}

pub struct PocketVoice {
    pub config: PocketConfig,
    pub reference: ReferenceVoice,
}

#[derive(Debug)]
pub enum StartError {
    Runtime(std::io::Error),
    Recognition(vox_stt::Error),
    Kokoro(vox_tts::Error),
    Pocket(vox_tts::Error),
    DeviceMismatch,
}

impl fmt::Display for StartError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(error) => write!(formatter, "GPU runtime: {error}"),
            Self::Recognition(error) => write!(formatter, "Parakeet startup: {error}"),
            Self::Kokoro(error) => write!(formatter, "Kokoro startup: {error}"),
            Self::Pocket(error) => write!(formatter, "Pocket configuration: {error}"),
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
        pocket: Option<PocketVoice>,
    ) -> Result<Self, StartError> {
        if stt.cuda_device != kokoro.cuda_device
            || pocket
                .as_ref()
                .is_some_and(|voice| voice.config.cuda_device != stt.cuda_device)
        {
            return Err(StartError::DeviceMismatch);
        }
        let gpu = Gpu::start().map_err(StartError::Runtime)?;
        let pocket = pocket
            .map(|voice| {
                let adapter = Pocket::new(voice.config)?;
                let tts = Tts::new(gpu.clone(), adapter)?;
                Ok::<_, vox_tts::Error>((tts, voice.reference))
            })
            .transpose()
            .map_err(StartError::Pocket)?;
        let stt = Stt::start_on(gpu.clone(), stt).map_err(StartError::Recognition)?;
        let kokoro = Tts::start_on(gpu, kokoro).map_err(StartError::Kokoro)?;
        Ok(Self {
            stt,
            tts: SynthesisModels::new(kokoro, pocket),
        })
    }

    pub fn kokoro(&self) -> &Tts<Kokoro> {
        self.tts.kokoro()
    }

    pub fn shutdown(&self) {
        self.tts.shutdown();
        self.stt.shutdown();
    }
}
