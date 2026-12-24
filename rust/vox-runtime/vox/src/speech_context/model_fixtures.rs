//! Test access to the downloaded speech-context models and their audio clips.
//!
//! `VOX_CONTEXT_MODELS` names a directory holding `speech-context/sense-voice`,
//! `speech-context/sounds` and `fixtures/` with the 16 kHz mono clips; tests
//! that need it skip when the variable is unset.

use std::path::{Path, PathBuf};

/// The models directory from `VOX_CONTEXT_MODELS`, or `None` to skip the test.
pub(super) fn models_dir() -> Option<PathBuf> {
    std::env::var_os("VOX_CONTEXT_MODELS").map(PathBuf::from)
}

/// The directory of one speech-context model inside `models`.
pub(super) fn model_dir(models: &Path, name: &str) -> PathBuf {
    models.join("speech-context").join(name)
}

/// Reads a 16 kHz mono 16-bit WAV clip from the fixtures as samples in
/// `-1.0..=1.0`.
pub(super) fn read_clip(models: &Path, name: &str) -> Vec<f32> {
    let mut reader =
        hound::WavReader::open(models.join("fixtures").join(name)).expect("fixture clip opens");
    let spec = reader.spec();
    assert_eq!(
        (spec.channels, spec.sample_rate, spec.bits_per_sample),
        (1, 16_000, 16)
    );
    reader
        .samples::<i16>()
        .map(|sample| f32::from(sample.expect("fixture sample decodes")) / 32768.0)
        .collect()
}
