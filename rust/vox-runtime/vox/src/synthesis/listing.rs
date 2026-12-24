//! The voices each configured model offers: presets, the configured
//! Chatterbox reference and saved voices.

use super::{catalog::CHATTERBOX_VOICE, SynthesisModels};
use crate::{models::Kind, voices, Vox};

impl Vox {
    /// Lists the voices of every configured synthesis model, or of the one
    /// `model` names. Fails for a model that is not a synthesis model, or
    /// when the voice store cannot be read.
    pub(crate) async fn list_voices(
        &self,
        model: Option<&str>,
    ) -> Result<Vec<voices::Metadata>, voices::Error> {
        let model = model
            .filter(|name| !name.is_empty())
            .map(|name| self.select_requested_model(name, Kind::Tts))
            .transpose()
            .map_err(voices::Error::ModelSelection)?;
        self.tts.list_voices(model).await
    }
}

impl SynthesisModels {
    async fn list_voices(
        &self,
        requested: Option<&str>,
    ) -> Result<Vec<voices::Metadata>, voices::Error> {
        let mut voices = Vec::new();
        for model in self
            .configured_models()
            .filter(|model| requested.is_none_or(|name| name == model.model))
        {
            voices.extend(model.presets.iter().map(|preset| {
                voices::Metadata::available(
                    preset.id,
                    preset.id,
                    model.model,
                    preset.language,
                    preset.gender,
                    false,
                )
            }));
            if model.reference_voice {
                self.append_reference_voices(model.model, &mut voices)
                    .await?;
            }
        }
        Ok(voices)
    }

    async fn append_reference_voices(
        &self,
        model: &'static str,
        voices: &mut Vec<voices::Metadata>,
    ) -> Result<(), voices::Error> {
        if self
            .chatterbox
            .as_ref()
            .is_some_and(|(_, reference)| reference.is_some())
        {
            voices.push(voices::Metadata::available(
                CHATTERBOX_VOICE,
                "Configured reference",
                model,
                "en",
                None,
                true,
            ));
        }
        if let Some(store) = self.voice_store() {
            voices.extend(store.list().await?);
        }
        Ok(())
    }
}
