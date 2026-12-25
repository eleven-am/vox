//! Narrating articles: whole-text synthesis and the chunked narration voice.

use std::sync::Arc;

use vox_tts::{GenerationParams, Request, Synthesis, Usage};

use super::{engine::SynthesisEngine, Model, SynthesisModels};
use crate::{models::Kind, Vox};

/// A voice resolved for narrating an article chunk by chunk.
pub(crate) struct NarrationVoice<'a> {
    engine: SynthesisEngine<'a>,
    request: Arc<Request>,
    /// The resolved synthesis model name.
    pub model: String,
    /// The default chunk length in characters for this model.
    pub chunk_chars: usize,
}

impl NarrationVoice<'_> {
    /// Synthesizes one chunk of the article.
    pub(crate) fn synthesize(&self, text: String) -> vox_tts::Result<Synthesis> {
        self.engine
            .synthesize_shared_text(self.request.clone(), text)
    }
}

impl Vox {
    /// Resolves the narration voice for a requested model, voice and
    /// language. Fails for an unknown model or an invalid voice, language or
    /// generation setting.
    pub(crate) async fn narration_voice(
        &self,
        model: &str,
        voice: &str,
        language: &str,
        speed: f32,
        generation: GenerationParams,
    ) -> Result<NarrationVoice<'_>, crate::speech::Error> {
        let model = self
            .select_requested_model(model, Kind::Tts)
            .map_err(crate::speech::Error::ModelSelection)?;
        Ok(self
            .tts
            .narration_voice(model, voice, language, speed, generation)
            .await?)
    }
}

impl SynthesisModels {
    async fn narration_voice(
        &self,
        model: &str,
        voice: &str,
        language: &str,
        speed: f32,
        generation: GenerationParams,
    ) -> vox_tts::Result<NarrationVoice<'_>> {
        let selected = self.select_voice(model, voice, language)?;
        let model = self.session_model(&selected)?;
        let chunk_chars = match selected.model {
            Model::Kokoro => 250,
            Model::Chatterbox => 200,
        };
        let (engine, request) = self
            .resolve_engine(selected, Usage::Article, speed, generation)
            .await?;
        engine.validate(&request)?;
        Ok(NarrationVoice {
            engine,
            request: Arc::new(request),
            model,
            chunk_chars,
        })
    }

    /// Synthesizes a whole article with the requested model, voice and
    /// language.
    pub(crate) async fn synthesize_article(
        &self,
        model: &str,
        voice: &str,
        language: &str,
        speed: f32,
        generation: GenerationParams,
        text: String,
    ) -> vox_tts::Result<Synthesis> {
        let selected = self.select_voice(model, voice, language)?;
        self.with_voice(
            selected,
            Usage::Article,
            speed,
            generation,
            |engine, request| engine.synthesize_text(request, text),
        )
        .await
    }
}
