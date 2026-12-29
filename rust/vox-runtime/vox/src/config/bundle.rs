//! The model and worker paths of the image bundle, the single owner of every
//! path `vox serve` and `vox check-bundle` use.

use std::{
    error::Error,
    fs, io,
    path::{Path, PathBuf},
};

/// Directory the image bundles Parakeet, Kokoro, Chatterbox, Smart Turn and
/// the SenseVoice-Small and CED-small speech-context models in.
pub const BUNDLED_MODELS: &str = "/opt/vox/models";

const STT_WORKER: &str = "/usr/local/bin/vox-stt-cuda-worker";
const KOKORO_WORKER: &str = "/usr/local/bin/vox-kokoro-cuda-worker";
const CHATTERBOX_WORKER: &str = "/usr/local/bin/vox-chatterbox-cuda-worker";
const SILERO_MODEL: &str = "/usr/local/share/vox-stt/silero_vad.onnx";

/// Every model path of the bundle; the worker executables are fixed image
/// locations owned by this module.
pub struct Bundle {
    smart_turn: PathBuf,
    parakeet: PathBuf,
    parakeet_warmup_wav: PathBuf,
    silero: PathBuf,
    kokoro: PathBuf,
    chatterbox: PathBuf,
    chatterbox_default_voice: PathBuf,
    speech_context: PathBuf,
}

#[derive(Clone, Copy)]
enum Kind {
    File,
    Directory,
}

/// The speech-recognition worker's configuration for explicit model paths.
pub fn stt_config(parakeet: &Path, warmup_wav: &Path, silero: &Path) -> vox_stt::Config {
    vox_stt::Config {
        cuda_worker: PathBuf::from(STT_WORKER),
        cuda_device: 0,
        parakeet_directory: parakeet.into(),
        silero_model: silero.into(),
        cuda_warmup_wav: warmup_wav.into(),
        limits: vox_stt::Limits::default(),
    }
}

/// The Kokoro worker's configuration for an explicit model directory.
pub fn kokoro_config(model_directory: &Path) -> vox_tts::KokoroConfig {
    vox_tts::KokoroConfig {
        cuda_worker: PathBuf::from(KOKORO_WORKER),
        cuda_device: 0,
        model_directory: model_directory.into(),
    }
}

impl Bundle {
    /// The bundle whose models live under `models`; Silero sits at its fixed
    /// image location.
    pub fn in_directory(models: &Path) -> Self {
        let parakeet = models.join("parakeet");
        let chatterbox = models.join("chatterbox");
        Self {
            smart_turn: models.join("smart-turn.onnx"),
            parakeet_warmup_wav: parakeet.join("source.wav"),
            parakeet,
            silero: PathBuf::from(SILERO_MODEL),
            kokoro: models.join("kokoro"),
            chatterbox_default_voice: chatterbox.join("default-voice.wav"),
            chatterbox,
            speech_context: models.join("speech-context"),
        }
    }

    /// The Smart Turn model file.
    pub fn smart_turn(&self) -> &Path {
        &self.smart_turn
    }

    /// The Chatterbox model directory.
    pub fn chatterbox(&self) -> &Path {
        &self.chatterbox
    }

    /// The Chatterbox worker executable.
    pub fn chatterbox_worker(&self) -> &Path {
        Path::new(CHATTERBOX_WORKER)
    }

    /// The speech-recognition worker's configuration over this bundle.
    pub fn stt_config(&self) -> vox_stt::Config {
        stt_config(&self.parakeet, &self.parakeet_warmup_wav, &self.silero)
    }

    /// The Kokoro worker's configuration over this bundle.
    pub fn kokoro_config(&self) -> vox_tts::KokoroConfig {
        kokoro_config(&self.kokoro)
    }

    /// The speech-context directory when the bundle has it, so `serve` runs
    /// speech context only then. Fails when the entry exists but is not a
    /// directory or cannot be inspected.
    pub fn speech_context_if_present(&self) -> Result<Option<PathBuf>, Box<dyn Error>> {
        let directory = &self.speech_context;
        match fs::metadata(directory) {
            Ok(metadata) if metadata.is_dir() => Ok(Some(directory.clone())),
            Ok(_) => Err(format!("{} is not a directory", directory.display()).into()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(format!("{}: {error}", directory.display()).into()),
        }
    }

    /// The bundled default Chatterbox voice, when the file exists.
    pub fn default_voice_if_present(&self) -> Option<PathBuf> {
        self.chatterbox_default_voice
            .is_file()
            .then(|| self.chatterbox_default_voice.clone())
    }

    /// Verifies the image bundle is complete. Unlike `serve`, the image
    /// requires every entry, including the speech-context directory and the
    /// default voice: each model and worker must exist as the right kind of
    /// entry. The runtime user must be able to execute each worker, and
    /// Smart Turn must load on the CPU with its digest checked.
    /// Fails naming the first missing or invalid path.
    pub fn check(&self) -> Result<(), Box<dyn Error>> {
        let Self {
            smart_turn,
            parakeet,
            parakeet_warmup_wav,
            silero,
            kokoro,
            chatterbox,
            chatterbox_default_voice,
            speech_context,
        } = self;
        let required = [
            (smart_turn.as_path(), Kind::File),
            (parakeet, Kind::Directory),
            (parakeet_warmup_wav, Kind::File),
            (kokoro, Kind::Directory),
            (chatterbox, Kind::Directory),
            (chatterbox_default_voice, Kind::File),
            (speech_context, Kind::Directory),
            (silero, Kind::File),
        ];
        for (path, kind) in required {
            check_entry(path, kind)?;
        }
        for worker in [STT_WORKER, KOKORO_WORKER, CHATTERBOX_WORKER] {
            check_worker(Path::new(worker))?;
        }
        vox_stt::SmartTurn::load(smart_turn)?;
        Ok(())
    }
}

fn check_worker(path: &Path) -> Result<(), String> {
    use rustix::fs::{accessat, Access, AtFlags, CWD};

    check_entry(path, Kind::File)?;
    accessat(CWD, path, Access::EXEC_OK, AtFlags::EACCESS)
        .map_err(|error| format!("{} is not executable: {error}", path.display()))
}

fn check_entry(path: &Path, kind: Kind) -> Result<(), String> {
    let metadata = fs::metadata(path).map_err(|error| format!("{}: {error}", path.display()))?;
    match kind {
        Kind::File if !metadata.is_file() => Err(format!("{} is not a file", path.display())),
        Kind::Directory if !metadata.is_dir() => {
            Err(format!("{} is not a directory", path.display()))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests;
