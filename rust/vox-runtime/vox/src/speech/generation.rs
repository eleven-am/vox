//! Synthesizing a whole text into speech.

use vox_tts::{GenerationParams, Synthesis};

use super::Error;
use crate::{models::Kind, Vox};

/// Returns the speaking rate to synthesize with.
///
/// A missing or non-positive speed means the normal rate; any other value is
/// clamped to the 0.5–2.0 range the engines support, as Python Vox does.
pub(crate) fn synthesis_speed(speed: f32) -> f32 {
    if speed > 0.0 {
        speed.clamp(0.5, 2.0)
    } else {
        1.0
    }
}

/// A request to speak `input` with a model and voice.
pub(crate) struct SpeechRequest {
    /// The text to speak.
    pub input: String,
    /// The requested synthesis model; empty selects the default.
    pub model: String,
    /// The voice to speak with.
    pub voice: String,
    /// The speaking rate.
    pub speed: f32,
    /// The language of `input`.
    pub language: String,
    /// Model-specific generation parameters.
    pub generation: GenerationParams,
}

impl Vox {
    /// Synthesizes `req.input`. Fails for blank input, an unknown or
    /// non-synthesis model, and engine errors.
    pub(crate) async fn generate_speech(&self, req: SpeechRequest) -> Result<Synthesis, Error> {
        if req.input.trim().is_empty() {
            return Err(Error::Invalid("Speech input must be nonempty"));
        }
        let model = self
            .select_requested_model(&req.model, Kind::Tts)
            .map_err(Error::ModelSelection)?;
        self.tts
            .synthesize_article(
                model,
                &req.voice,
                &req.language,
                req.speed,
                req.generation,
                req.input,
            )
            .await
            .map_err(Error::from)
    }
}
