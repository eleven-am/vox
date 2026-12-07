#![forbid(unsafe_code)]

mod conversation;
pub mod grpc;

use std::fmt;

use vox_runtime::Gpu;
use vox_stt::Stt;
use vox_tts::{Kokoro, KokoroConfig, Tts};

pub struct Vox {
    pub stt: Stt,
    pub tts: Tts<Kokoro>,
}

#[derive(Debug)]
pub enum StartError {
    Runtime(std::io::Error),
    Recognition(vox_stt::Error),
    Synthesis(vox_tts::Error),
    DeviceMismatch,
}

impl fmt::Display for StartError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(error) => write!(formatter, "GPU runtime: {error}"),
            Self::Recognition(error) => write!(formatter, "Parakeet startup: {error}"),
            Self::Synthesis(error) => write!(formatter, "Kokoro startup: {error}"),
            Self::DeviceMismatch => {
                formatter.write_str("Parakeet and Kokoro must use the same CUDA device")
            }
        }
    }
}

impl std::error::Error for StartError {}

impl Vox {
    pub fn start(stt: vox_stt::Config, tts: KokoroConfig) -> Result<Self, StartError> {
        if stt.cuda_device != tts.cuda_device {
            return Err(StartError::DeviceMismatch);
        }
        let gpu = Gpu::start().map_err(StartError::Runtime)?;
        let stt = Stt::start_on(gpu.clone(), stt).map_err(StartError::Recognition)?;
        let tts = Tts::start_on(gpu, tts).map_err(StartError::Synthesis)?;
        Ok(Self { stt, tts })
    }

    pub fn shutdown(&self) {
        self.tts.shutdown();
        self.stt.shutdown();
    }
}
