//! The sound track: CED-small's score for every AudioSet class in each
//! overlapping frame of a turn or recording.

mod catalogue;
mod ontology;
mod windowing;

#[cfg(test)]
mod tests;

use std::path::Path;

use sherpa_onnx::{AudioTagging, AudioTaggingConfig};

use self::windowing::{frame_ranges, FRAME_SAMPLES};
use super::{
    cancellation::Cancellation,
    model_error::{require_file, ModelError},
    observations::{SoundClass, SoundFrame, SoundObservations},
    sample_time::{sample_ms, SAMPLE_RATE},
};

const MODEL_FILE: &str = "model.int8.onnx";

/// The CED-small int8 audio tagger and its class catalogue, loaded once and
/// shared by every analysis.
pub(crate) struct SoundModel {
    tagging: AudioTagging,
    classes: Vec<SoundClass>,
}

impl SoundModel {
    /// Loads the model, its labels and the ontology from `directory` onto
    /// `threads` CPU threads.
    pub(crate) fn load(directory: &Path, threads: usize) -> Result<Self, ModelError> {
        let model = require_file(directory, MODEL_FILE)?;
        let catalogue::Catalogue {
            classes,
            labels_path,
        } = catalogue::load(directory)?;
        let threads = i32::try_from(threads)
            .map_err(|_| ModelError::Invalid("thread count out of range".into()))?;

        let mut config = AudioTaggingConfig::default();
        config.model.ced = Some(path_text(&model)?);
        config.model.num_threads = threads;
        config.labels = Some(path_text(&labels_path)?);
        config.top_k = class_count(&classes)?;
        let tagging = AudioTagging::create(&config).ok_or(ModelError::Engine("CED"))?;
        Ok(Self { tagging, classes })
    }

    /// Scores every frame of 16 kHz mono `samples_16k` against the whole
    /// catalogue; no samples give no frames. Fails with
    /// [`ModelError::Cancelled`] when `cancellation` is set before a frame
    /// starts.
    pub(crate) fn observe(
        &self,
        samples_16k: &[f32],
        cancellation: &Cancellation,
    ) -> Result<SoundObservations, ModelError> {
        let frames = frame_ranges(samples_16k.len())
            .into_iter()
            .map(|range| {
                cancellation.check()?;
                Ok(SoundFrame {
                    start_ms: sample_ms(range.start),
                    end_ms: sample_ms(range.end),
                    scores: self.score(frame_samples(samples_16k, range))?,
                })
            })
            .collect::<Result<_, ModelError>>()?;
        Ok(SoundObservations {
            classes: self.classes.clone(),
            frames,
        })
    }

    fn score(&self, samples: Vec<f32>) -> Result<Vec<f32>, ModelError> {
        let stream = self.tagging.create_stream();
        stream.accept_waveform(SAMPLE_RATE as i32, &samples);
        let events = self.tagging.compute(&stream, class_count(&self.classes)?);
        let mut scores = vec![f32::NAN; self.classes.len()];
        for event in &events {
            let slot = usize::try_from(event.index)
                .ok()
                .and_then(|index| scores.get_mut(index))
                .ok_or_else(|| {
                    ModelError::Invalid(format!("CED returned class index {}", event.index))
                })?;
            *slot = event.prob;
        }
        if events.len() != scores.len() || scores.iter().any(|score| score.is_nan()) {
            return Err(ModelError::Invalid("CED did not score every class".into()));
        }
        Ok(scores)
    }
}

fn frame_samples(samples: &[f32], range: std::ops::Range<usize>) -> Vec<f32> {
    let mut frame = vec![0.0; FRAME_SAMPLES];
    let available = &samples[range.start..range.end.min(samples.len())];
    frame[..available.len()].copy_from_slice(available);
    frame
}

fn class_count(classes: &[SoundClass]) -> Result<i32, ModelError> {
    i32::try_from(classes.len()).map_err(|_| ModelError::Invalid("too many classes".into()))
}

fn path_text(path: &Path) -> Result<String, ModelError> {
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| ModelError::Invalid(format!("unusable model path {}", path.display())))
}
