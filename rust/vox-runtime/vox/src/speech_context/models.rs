//! The loaded speech-context models and the analysis they run on one turn
//! or recording.

use std::{error::Error, path::Path};

use super::{
    audio::AnalysisAudio, cancellation::Cancellation, context::Context, model_error::ModelError,
    reduce::reduce_speech_context, sounds::SoundModel, speaker::SpeakerModel,
};

const SPEAKER_DIRECTORY: &str = "sense-voice";
const SOUNDS_DIRECTORY: &str = "sounds";
const THREADS_PER_MODEL: usize = 2;

/// The speaker and sound models, loaded once and shared by every analysis.
pub(super) struct Models {
    speaker: SpeakerModel,
    sounds: SoundModel,
}

impl Models {
    /// Loads both models from the subdirectories of `directory`; blocks while
    /// the models load.
    pub(super) fn load(directory: &Path) -> Result<Self, ModelError> {
        Ok(Self {
            speaker: SpeakerModel::load(&directory.join(SPEAKER_DIRECTORY), THREADS_PER_MODEL)?,
            sounds: SoundModel::load(&directory.join(SOUNDS_DIRECTORY), THREADS_PER_MODEL)?,
        })
    }

    /// The context of `audio`. A track whose model fails is reported
    /// unavailable; fails when the audio cannot be read or an observation
    /// breaks its owner's contract; fails with [`ModelError::Cancelled`] when
    /// `cancellation` is set. Blocks until the analysis finishes or is
    /// cancelled.
    pub(super) fn analyze(
        &self,
        audio: AnalysisAudio,
        cancellation: &Cancellation,
    ) -> Result<Context, Box<dyn Error + Send + Sync>> {
        let timing = audio.timing();
        let samples = audio.into_samples()?;
        let speaker = track("speaker", self.speaker.windows(&samples, cancellation))?;
        let sounds = track("sounds", self.sounds.observe(&samples, cancellation))?;
        Ok(reduce_speech_context(
            speaker.as_deref(),
            sounds.as_ref(),
            timing,
        )?)
    }
}

/// A track's observations, or `None` after logging why its model failed;
/// cancellation is not a model failure and passes through.
fn track<T>(name: &str, result: Result<T, ModelError>) -> Result<Option<T>, ModelError> {
    match result {
        Ok(observations) => Ok(Some(observations)),
        Err(ModelError::Cancelled) => Err(ModelError::Cancelled),
        Err(error) => {
            tracing::warn!("Speech context {name} track failed: {error}");
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests;
