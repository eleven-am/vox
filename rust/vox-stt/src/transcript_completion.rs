use std::{path::Path, sync::Arc};

use ort::{ep::CPU, inputs, session::Session, value::TensorRef};
use tokenizers::{Tokenizer, TruncationParams};
use tokio::sync::Mutex;
use vox_runtime::cuda::checked_asset;

use crate::{AbortQueuedScore, Error, Result};

const MODEL_SHA256: &str = "67be31dac7c49abd43a277a105222c9031a0e22ac37f0e22dab395f68b318fc9";
const TOKENIZER_SHA256: &str = "b7cc6d8599efc7f57ee2fe874a7e29b82038c5dfd03a442652c2afea13fe41e5";
const MAX_TOKENS: usize = 256;

#[derive(Clone)]
pub struct TranscriptCompletion(Arc<Mutex<Scorer>>);

struct Scorer {
    session: Session,
    tokenizer: Tokenizer,
}

impl TranscriptCompletion {
    pub fn load(directory: &Path) -> Result<Self> {
        let model = checked_asset(&directory.join("model_quant.onnx"), MODEL_SHA256)
            .map_err(Error::Resource)?;
        let tokenizer = checked_asset(&directory.join("tokenizer.json"), TOKENIZER_SHA256)
            .map_err(Error::Resource)?;
        let mut tokenizer = Tokenizer::from_file(tokenizer).map_err(model_error)?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: MAX_TOKENS,
                ..TruncationParams::default()
            }))
            .map_err(model_error)?;
        let session = Session::builder()
            .map_err(model_error)?
            .with_execution_providers([CPU::default().build()])
            .map_err(model_error)?
            .with_intra_threads(1)
            .map_err(model_error)?
            .with_inter_threads(1)
            .map_err(model_error)?
            .commit_from_file(model)
            .map_err(model_error)?;
        Ok(Self(Arc::new(Mutex::new(Scorer { session, tokenizer }))))
    }

    pub async fn score(&self, text: String) -> Result<f32> {
        let mut scorer = self.0.clone().lock_owned().await;
        let score = tokio::task::spawn_blocking(move || scorer.score(&text));
        let _abort_queued = AbortQueuedScore(score.abort_handle());
        score.await.map_err(model_error)?
    }
}

impl Scorer {
    fn score(&mut self, text: &str) -> Result<f32> {
        let encoding = self.tokenizer.encode(text, true).map_err(model_error)?;
        let ids: Vec<_> = encoding.get_ids().iter().copied().map(i64::from).collect();
        let mask: Vec<_> = encoding
            .get_attention_mask()
            .iter()
            .copied()
            .map(i64::from)
            .collect();
        let shape = [1, ids.len()];
        let inputs = TensorRef::from_array_view((shape, ids.as_slice())).map_err(model_error)?;
        let mask = TensorRef::from_array_view((shape, mask.as_slice())).map_err(model_error)?;
        let outputs = self
            .session
            .run(inputs!["input_ids" => inputs, "attention_mask" => mask])
            .map_err(model_error)?;
        if outputs.len() != 1 {
            return Err(model_error("expected one logits output"));
        }
        let (_, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(model_error)?;
        completion_probability(logits)
    }
}

fn completion_probability(logits: &[f32]) -> Result<f32> {
    match logits {
        [continuation, complete] if continuation.is_finite() && complete.is_finite() => {
            Ok(1.0 / (1.0 + (continuation - complete).exp()))
        }
        _ => Err(model_error(
            "expected finite continuation and completion logits",
        )),
    }
}

fn model_error(error: impl std::fmt::Display) -> Error {
    Error::Model(format!("multilingual transcript completion: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_the_completion_class_without_overflowing() {
        assert_eq!(completion_probability(&[1_000.0, 1_000.0]).unwrap(), 0.5);
        assert_eq!(completion_probability(&[-1_000.0, 1_000.0]).unwrap(), 1.0);
        assert_eq!(completion_probability(&[1_000.0, -1_000.0]).unwrap(), 0.0);
        assert!(completion_probability(&[0.0, f32::NAN]).is_err());
    }
}
