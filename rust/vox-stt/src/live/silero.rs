//! The verified Silero voice activity model shared by every live session.

use std::path::Path;

use sherpa_onnx::{SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};
use vox_runtime::cuda::checked_asset;

use super::{mode::LiveMode, segmenter::Segmenter, MIN_SPEECH_SECONDS, VAD_FRAME, VAD_PAUSE_MS};
use crate::{Error, Result, MAX_WINDOW_SAMPLES, SAMPLE_RATE};

const SILERO_SHA256: &str = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3";

/// The Silero detector configuration; each session builds its own detector from it.
#[derive(Clone)]
pub(crate) struct Silero(VadModelConfig);

impl Silero {
    /// Loads the model after checking its SHA-256, and proves a detector can be built.
    ///
    /// Fails with [`Error::Model`] for a missing, altered or unloadable model.
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let model =
            checked_asset(path, SILERO_SHA256).map_err(|error| Error::Model(error.to_string()))?;
        let silero = Self(VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(model),
                threshold: 0.5,
                min_silence_duration: VAD_PAUSE_MS as f32 / 1_000.0,
                min_speech_duration: MIN_SPEECH_SECONDS,
                window_size: VAD_FRAME as i32,
                max_speech_duration: MAX_WINDOW_SAMPLES as f32 / SAMPLE_RATE as f32 + 1.0,
            },
            sample_rate: SAMPLE_RATE as i32,
            num_threads: 1,
            provider: Some("cpu".into()),
            ..Default::default()
        });
        silero.segmenter(LiveMode::default())?;
        Ok(silero)
    }

    /// Builds a fresh segmenter with its own detector for a session in `mode`.
    pub(super) fn segmenter(&self, mode: LiveMode) -> Result<Segmenter> {
        let detector =
            VoiceActivityDetector::create(&self.0, self.0.silero_vad.max_speech_duration + 1.0)
                .ok_or_else(|| Error::Model("could not initialize Silero".into()))?;
        Ok(Segmenter::new(detector, mode))
    }
}
