use std::{
    fs,
    path::Path,
    sync::{Arc, Mutex},
};

use brisvox_inference::mel::{WhisperLogMel, FEATURES, FRAMES, N_MELS, WINDOW_SAMPLES};
use ort::{
    ep::CPU,
    inputs,
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use vox_stt::{turn_replay::Detector, Error};

use crate::Result;

#[derive(Deserialize)]
struct ModelPin {
    smart_turn: PinnedModel,
}

#[derive(Deserialize)]
struct PinnedModel {
    sha256: String,
}

struct SmartTurn {
    session: Session,
    extractor: WhisperLogMel,
    window: Vec<f32>,
    features: Vec<f32>,
}

impl SmartTurn {
    fn new(model: &Path) -> Result<Self> {
        Ok(Self {
            session: open_model(model)?,
            extractor: WhisperLogMel::new(),
            window: vec![0.0; WINDOW_SAMPLES],
            features: vec![0.0; FEATURES],
        })
    }

    fn score(&mut self, audio: &[f32]) -> Result<f32> {
        right_align_audio(&mut self.window, audio);
        self.extractor.compute(&self.window, &mut self.features)?;
        completion_probability(&mut self.session, &self.features)
    }
}

pub(super) fn detector(model: &Path) -> Result<Detector> {
    let scorer = Mutex::new(SmartTurn::new(model)?);
    Ok(Arc::new(move |audio| {
        scorer
            .lock()
            .map_err(|_| Error::Model("Smart Turn scorer lock poisoned".into()))?
            .score(audio)
            .map_err(|error| Error::Model(error.to_string()))
    }))
}

pub(super) fn score_reference_features(model: &Path, path: &Path) -> Result<f32> {
    let bytes = fs::read(path)?;
    if bytes.len() != FEATURES * size_of::<f32>() {
        return Err("Smart Turn feature tensor has the wrong length".into());
    }
    let features: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    completion_probability(&mut open_model(model)?, &features)
}

fn open_model(model: &Path) -> Result<Session> {
    let pin: ModelPin = serde_json::from_str(include_str!("../fixtures.json"))?;
    let bytes = fs::read(model)?;
    if format!("{:x}", Sha256::digest(&bytes)) != pin.smart_turn.sha256 {
        return Err("Smart Turn checksum mismatch".into());
    }
    Ok(Session::builder()?
        .with_execution_providers([CPU::default().with_arena_allocator(true).build()])?
        .with_intra_threads(1)?
        .with_inter_threads(1)?
        .with_optimization_level(GraphOptimizationLevel::All)?
        .commit_from_memory(&bytes)?)
}

fn completion_probability(session: &mut Session, features: &[f32]) -> Result<f32> {
    let input = TensorRef::from_array_view(([1usize, N_MELS, FRAMES], features))?;
    let outputs = session.run(inputs!["input_features" => input])?;
    let (_, values) = outputs
        .get("logits")
        .ok_or("Smart Turn returned no logits tensor")?
        .try_extract_tensor::<f32>()?;
    match values {
        [probability] if (0.0..=1.0).contains(probability) => Ok(*probability),
        _ => Err("Smart Turn returned an invalid probability".into()),
    }
}

fn right_align_audio(window: &mut [f32], audio: &[f32]) {
    let tail = &audio[audio.len().saturating_sub(window.len())..];
    let (leading_silence, samples) = window.split_at_mut(window.len() - tail.len());
    leading_silence.fill(0.0);
    samples.copy_from_slice(tail);
}

#[cfg(test)]
mod tests {
    use super::right_align_audio;

    #[test]
    fn scoring_window_keeps_recent_audio_and_clears_previous_samples() {
        let mut window = [0.0; 4];
        right_align_audio(&mut window, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(window, [2.0, 3.0, 4.0, 5.0]);
        right_align_audio(&mut window, &[6.0, 7.0]);
        assert_eq!(window, [0.0, 0.0, 6.0, 7.0]);
    }
}
