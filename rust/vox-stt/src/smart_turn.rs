//! Smart Turn, the acoustic end-of-turn model, run with ONNX Runtime on the
//! CPU.

use std::{fs, io, path::Path, sync::Arc};

use brisvox_inference::mel::{WhisperLogMel, FEATURES, FRAMES, N_MELS, WINDOW_SAMPLES};
use ort::{
    ep::CPU,
    inputs,
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;
use tokio::task::AbortHandle;

use crate::{Error, Result};

/// The SHA-256 digest of the Smart Turn model file Vox accepts.
pub const MODEL_SHA256: &str = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f";
pub(crate) const AUDIO_LIMIT: usize = WINDOW_SAMPLES;
/// The Smart Turn model's own completion threshold on its score.
pub const COMPLETE_THRESHOLD: f32 = 0.5;

struct AbortQueuedScore(AbortHandle);

impl Drop for AbortQueuedScore {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// The Smart Turn end-of-turn model, scored on the CPU one pause at a time.
/// Clones share it.
#[derive(Clone)]
pub struct SmartTurn(Arc<Mutex<Scorer>>);

struct Scorer {
    session: Session,
    extractor: WhisperLogMel,
    window: Vec<f32>,
    features: Vec<f32>,
}

impl SmartTurn {
    /// Loads the model from `path`, failing if its digest is not
    /// [`MODEL_SHA256`]. Every error names `path`.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|error| {
            Error::Resource(io::Error::new(
                error.kind(),
                format!("{}: {error}", path.display()),
            ))
        })?;
        if format!("{:x}", Sha256::digest(&bytes)) != MODEL_SHA256 {
            return Err(Error::Model(format!(
                "{}: Smart Turn checksum mismatch",
                path.display()
            )));
        }
        Self::from_bytes(&bytes).map_err(|error| match error {
            Error::Model(reason) => Error::Model(format!("{}: {reason}", path.display())),
            other => other,
        })
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let session = Session::builder()
            .map_err(model_error)?
            .with_execution_providers([CPU::default().with_arena_allocator(true).build()])
            .map_err(model_error)?
            .with_intra_threads(1)
            .map_err(model_error)?
            .with_inter_threads(1)
            .map_err(model_error)?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(model_error)?
            .commit_from_memory(bytes)
            .map_err(model_error)?;
        Ok(Self(Arc::new(Mutex::new(Scorer {
            session,
            extractor: WhisperLogMel::new(),
            window: vec![0.0; WINDOW_SAMPLES],
            features: vec![0.0; FEATURES],
        }))))
    }

    pub(crate) async fn score_owned(
        &self,
        audio: Vec<f32>,
        #[cfg(feature = "turn-replay")] trace: Option<crate::turn_replay::PauseTrace>,
    ) -> Result<f32> {
        let mut scorer = self.0.clone().lock_owned().await;
        let score = tokio::task::spawn_blocking(move || {
            #[cfg(feature = "turn-replay")]
            if let Some(trace) = &trace {
                trace.detector_started();
            }
            let result = scorer.score(&audio);
            #[cfg(feature = "turn-replay")]
            if let Some(trace) = &trace {
                trace.detector_finished();
            }
            result
        });
        let _abort_queued = AbortQueuedScore(score.abort_handle());
        score.await.map_err(model_error)?
    }

    /// Scores silence once so the first real pause is not slowed by setup.
    pub async fn warm(&self) -> Result<()> {
        self.score_owned(
            Vec::new(),
            #[cfg(feature = "turn-replay")]
            None,
        )
        .await?;
        Ok(())
    }

    /// The probability that `audio` ends a complete turn, blocking the
    /// calling thread.
    #[cfg(feature = "turn-replay")]
    pub fn score(&self, audio: &[f32]) -> Result<f32> {
        self.0.blocking_lock().score(audio)
    }

    /// The number of log-mel features the model takes.
    #[cfg(feature = "turn-replay")]
    pub fn feature_count() -> usize {
        FEATURES
    }

    /// Scores precomputed log-mel `features`, to compare against a reference
    /// implementation's feature extraction.
    #[cfg(feature = "turn-replay")]
    pub fn score_reference_features(&self, features: &[f32]) -> Result<f32> {
        completion_probability(&mut self.0.blocking_lock().session, features)
    }
}

impl Scorer {
    fn score(&mut self, audio: &[f32]) -> Result<f32> {
        let Self {
            session,
            extractor,
            window,
            features,
        } = self;
        right_align_audio(window, audio);
        extractor.compute(window, features).map_err(model_error)?;
        completion_probability(session, features)
    }
}

fn completion_probability(session: &mut Session, features: &[f32]) -> Result<f32> {
    let input =
        TensorRef::from_array_view(([1usize, N_MELS, FRAMES], features)).map_err(model_error)?;
    let outputs = session
        .run(inputs!["input_features" => input])
        .map_err(model_error)?;
    let (_, values) = outputs
        .get("logits")
        .ok_or_else(|| Error::Model("Smart Turn returned no logits tensor".into()))?
        .try_extract_tensor::<f32>()
        .map_err(model_error)?;
    match values {
        [probability] if (0.0..=1.0).contains(probability) => Ok(*probability),
        _ => Err(Error::Model(
            "Smart Turn returned an invalid probability".into(),
        )),
    }
}

fn right_align_audio(window: &mut [f32], audio: &[f32]) {
    let tail = &audio[audio.len().saturating_sub(window.len())..];
    let (leading_silence, samples) = window.split_at_mut(window.len() - tail.len());
    leading_silence.fill(0.0);
    samples.copy_from_slice(tail);
}

fn model_error(error: impl std::fmt::Display) -> Error {
    Error::Model(format!("Smart Turn: {error}"))
}

#[cfg(test)]
mod tests {
    use super::{right_align_audio, SmartTurn};
    use std::path::Path;

    #[test]
    fn a_model_with_the_wrong_checksum_is_named_in_the_error() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("smart-turn.onnx");
        std::fs::write(&path, b"not the model").unwrap();
        let error = SmartTurn::load(&path).err().unwrap().to_string();
        assert!(error.contains(&path.display().to_string()), "{error}");
        assert!(error.contains("checksum"), "{error}");
    }

    #[test]
    fn a_missing_model_file_is_named_in_the_error() {
        let error = SmartTurn::load(Path::new("/nonexistent/smart-turn.onnx"))
            .err()
            .unwrap();
        assert!(error.to_string().contains("/nonexistent/smart-turn.onnx"));
    }

    #[test]
    fn each_score_uses_only_its_own_samples() {
        let mut window = [0.0; 4];
        right_align_audio(&mut window, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(window, [2.0, 3.0, 4.0, 5.0]);
        right_align_audio(&mut window, &[6.0, 7.0]);
        assert_eq!(window, [0.0, 0.0, 6.0, 7.0]);
    }
}
