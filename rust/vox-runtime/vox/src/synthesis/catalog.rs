//! The voice catalog: which model, voice and language a request resolves to
//! among the configured engines' capabilities.

#[cfg(test)]
mod tests;

use vox_tts::{Capabilities, Error, VoiceInfo};

use super::{generation_params, Model, ReplyOutput, SessionVoice, SynthesisModels};
use crate::{grpc::wire::ConversationResponseOutput, voices};

/// The voice ID of Chatterbox's configured default reference.
pub(super) const CHATTERBOX_VOICE: &str = "reference";

/// The language every Chatterbox voice speaks: generic English.
const CHATTERBOX_SPEECH: VoiceInfo = VoiceInfo {
    id: CHATTERBOX_VOICE,
    language: "en",
    gender: None,
};

/// The capabilities of the configured engines.
pub(super) struct VoiceCatalog<'a> {
    kokoro: &'a Capabilities,
    chatterbox: Option<&'a Capabilities>,
}

impl SynthesisModels {
    /// The catalog of the configured engines.
    pub(super) fn catalog(&self) -> VoiceCatalog<'_> {
        VoiceCatalog {
            kokoro: self.kokoro.capabilities(),
            chatterbox: self.chatterbox.as_ref().map(|(tts, _)| tts.capabilities()),
        }
    }
}

impl VoiceCatalog<'_> {
    /// Resolves a reply's voice from the session `default` and the reply's
    /// `output` overrides; a model switch drops the default voice and
    /// language.
    pub(super) fn reply(
        &self,
        default: &SessionVoice,
        output: ConversationResponseOutput,
    ) -> vox_tts::Result<(SessionVoice, ReplyOutput)> {
        let generation = generation_params(crate::grpc::struct_json_map(
            output.params.unwrap_or_default(),
        ))?;
        let model = output.model.as_deref().unwrap_or_default();
        let same_model = model.is_empty() || model == self.model_name(default.model)?;
        let voice = output
            .voice
            .as_deref()
            .unwrap_or(if same_model { &default.voice } else { "" });
        let language =
            output
                .language
                .as_deref()
                .unwrap_or(if same_model { &default.language } else { "" });
        let selected = self.select(default.model, model, voice, language)?;
        let effective = ReplyOutput {
            model: self.model_name(selected.model)?,
            voice: selected.voice.clone(),
            language: selected.language.clone(),
            speed: output.speed.unwrap_or(1.0),
            generation,
        };
        Ok((selected, effective))
    }

    /// Resolves the model, voice and language used for one synthesis.
    ///
    /// The voice speaks the language [`VoiceInfo::language_for`] picks for the
    /// requested tag; every Chatterbox voice speaks generic English.
    pub(super) fn select(
        &self,
        default: Model,
        model: &str,
        voice: &str,
        language: &str,
    ) -> vox_tts::Result<SessionVoice> {
        let model = match model {
            "" => default,
            name if name == self.kokoro.model => Model::Kokoro,
            vox_tts::CHATTERBOX_MODEL => Model::Chatterbox,
            _ => return Err(Error::Unsupported("unknown synthesis model")),
        };
        let capabilities = self.capabilities(model)?;
        let (voice, language) = match model {
            Model::Kokoro => {
                let voice = if voice.is_empty() {
                    capabilities
                        .default_voice
                        .ok_or(Error::Unsupported("model has no default voice"))?
                } else {
                    voice
                };
                let preset = capabilities
                    .presets
                    .iter()
                    .find(|preset| preset.id == voice)
                    .ok_or(Error::Unsupported("unknown synthesis voice"))?;
                let language = preset.language_for(language).ok_or(Error::Unsupported(
                    "requested language does not match the synthesis voice",
                ))?;
                (voice, language)
            }
            Model::Chatterbox => {
                let language = CHATTERBOX_SPEECH
                    .language_for(language)
                    .ok_or(Error::Unsupported("Chatterbox supports English text only"))?;
                let voice = if voice.is_empty() {
                    CHATTERBOX_VOICE
                } else {
                    voice
                };
                if voice != CHATTERBOX_VOICE && !voices::valid_id(voice) {
                    return Err(Error::Invalid("Unknown Chatterbox voice ID"));
                }
                (voice, language)
            }
        };
        Ok(SessionVoice {
            model,
            voice: voice.into(),
            language: language.into(),
        })
    }

    /// The capabilities of `model`; fails when it is not configured.
    pub(super) fn capabilities(&self, model: Model) -> vox_tts::Result<&Capabilities> {
        match model {
            Model::Kokoro => Ok(self.kokoro),
            Model::Chatterbox => self
                .chatterbox
                .ok_or(Error::Unsupported("Chatterbox is not configured")),
        }
    }

    /// The name of `model`; fails when it is not configured.
    pub(super) fn model_name(&self, model: Model) -> vox_tts::Result<&'static str> {
        Ok(self.capabilities(model)?.model)
    }
}
