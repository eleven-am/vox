//! The speaker track: SenseVoice's emotion and audio-event tag for each
//! overlapping window of a turn or recording.

mod tags;
mod windowing;

#[cfg(test)]
mod tests;

use std::path::Path;

use vox_sensevoice::Recognizer;

use super::{
    cancellation::Cancellation,
    model_error::{require_file, ModelError},
    observations::SpeakerWindow,
    sample_time::sample_ms,
};

const MODEL_FILE: &str = "model.int8.onnx";
const TOKENS_FILE: &str = "tokens.txt";

/// The SenseVoice-Small int8 model, loaded once and shared by every analysis.
pub(crate) struct SpeakerModel {
    recognizer: Recognizer,
}

impl SpeakerModel {
    /// Loads the model files from `directory` onto `threads` CPU threads.
    pub(crate) fn load(directory: &Path, threads: usize) -> Result<Self, ModelError> {
        let model = require_file(directory, MODEL_FILE)?;
        let tokens = require_file(directory, TOKENS_FILE)?;
        Ok(Self {
            recognizer: Recognizer::create(&model, &tokens, threads)?,
        })
    }

    /// Tags every window of 16 kHz mono `samples_16k`, in time order; no
    /// samples, or too few to span a millisecond, give no windows. Fails with [`ModelError::Cancelled`] when
    /// `cancellation` is set before a window starts.
    pub(crate) fn windows(
        &self,
        samples_16k: &[f32],
        cancellation: &Cancellation,
    ) -> Result<Vec<SpeakerWindow>, ModelError> {
        windowing::window_ranges(samples_16k.len())
            .into_iter()
            .map(|range| {
                cancellation.check()?;
                let tags = tags::parse(&self.recognizer.decode_json(&samples_16k[range.clone()])?)?;
                Ok(SpeakerWindow {
                    start_ms: sample_ms(range.start),
                    end_ms: sample_ms(range.end),
                    emotion: tags.emotion,
                    event: tags.event,
                })
            })
            .collect()
    }
}
