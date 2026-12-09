use vox_tts::{
    Capabilities, Error, Kokoro, Pocket, ReferenceVoice, Request, Synthesis, TextInput, Tts, Usage,
    Voice,
};

use crate::grpc::wire::ConversationResponseOutput;

const POCKET_VOICE: &str = "configured";

pub(crate) struct SynthesisModels {
    kokoro: Tts<Kokoro>,
    pocket: Option<(Tts<Pocket>, ReferenceVoice)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Model {
    Kokoro,
    Pocket,
}

pub(crate) struct SessionVoice {
    model: Model,
    voice: String,
    language: String,
}

pub(crate) struct OpenedReply {
    pub effective: ConversationResponseOutput,
    pub sample_rate: u32,
    pub input: TextInput,
    pub audio: Synthesis,
}

impl SynthesisModels {
    pub(crate) fn new(kokoro: Tts<Kokoro>, pocket: Option<(Tts<Pocket>, ReferenceVoice)>) -> Self {
        Self { kokoro, pocket }
    }

    pub(crate) fn kokoro(&self) -> &Tts<Kokoro> {
        &self.kokoro
    }

    pub(crate) fn shutdown(&self) {
        self.kokoro.shutdown();
        if let Some((tts, _)) = &self.pocket {
            tts.shutdown();
        }
    }

    pub(crate) fn session_voice(
        &self,
        model: &str,
        voice: &str,
        language: &str,
    ) -> vox_tts::Result<SessionVoice> {
        self.catalog().select(Model::Kokoro, model, voice, language)
    }

    pub(crate) fn open_reply(
        &self,
        default: &SessionVoice,
        output: Option<ConversationResponseOutput>,
    ) -> vox_tts::Result<OpenedReply> {
        let (selected, effective) = self.catalog().reply(default, output.unwrap_or_default())?;
        let speed = effective.speed.unwrap_or(1.0);
        let language = Some(selected.language);
        let (sample_rate, (input, audio)) = match selected.model {
            Model::Kokoro => (
                self.kokoro.capabilities().sample_rate,
                self.kokoro.open(Request {
                    usage: Usage::Reply,
                    voice: Voice::Preset(selected.voice),
                    speed,
                    language,
                })?,
            ),
            Model::Pocket => {
                let (tts, reference) = self.pocket.as_ref().ok_or(Error::Unsupported(
                    "Pocket needs a server-configured reference voice",
                ))?;
                (
                    tts.capabilities().sample_rate,
                    tts.open(Request {
                        usage: Usage::Reply,
                        voice: Voice::Reference(reference.clone()),
                        speed,
                        language,
                    })?,
                )
            }
        };
        Ok(OpenedReply {
            effective,
            sample_rate,
            input,
            audio,
        })
    }

    fn catalog(&self) -> VoiceCatalog<'_> {
        VoiceCatalog {
            kokoro: self.kokoro.capabilities(),
            pocket: self.pocket.as_ref().map(|(tts, _)| tts.capabilities()),
        }
    }
}

struct VoiceCatalog<'a> {
    kokoro: &'a Capabilities,
    pocket: Option<&'a Capabilities>,
}

impl VoiceCatalog<'_> {
    fn reply(
        &self,
        default: &SessionVoice,
        output: ConversationResponseOutput,
    ) -> vox_tts::Result<(SessionVoice, ConversationResponseOutput)> {
        if output
            .params
            .is_some_and(|params| !params.fields.is_empty())
        {
            return Err(Error::Unsupported("synthesis parameters are not supported"));
        }
        let model = output.model.as_deref().unwrap_or_default();
        let voice = output.voice.as_deref().unwrap_or(&default.voice);
        let language = output.language.as_deref().unwrap_or(&default.language);
        let selected = self.select(default.model, model, voice, language)?;
        let effective = ConversationResponseOutput {
            model: Some(self.model_name(selected.model)?.into()),
            voice: Some(selected.voice.clone()),
            language: Some(selected.language.clone()),
            speed: Some(output.speed.unwrap_or(1.0)),
            params: None,
        };
        Ok((selected, effective))
    }

    fn select(
        &self,
        default: Model,
        model: &str,
        voice: &str,
        language: &str,
    ) -> vox_tts::Result<SessionVoice> {
        let model = match model {
            "" => default,
            name if name == self.kokoro.model => Model::Kokoro,
            vox_tts::POCKET_MODEL => Model::Pocket,
            _ => return Err(Error::Unsupported("unknown synthesis model")),
        };
        let capabilities = self.capabilities(model)?;
        let language = if language.is_empty() { "en" } else { language };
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
                if language != "en" && language != preset.language {
                    return Err(Error::Unsupported(
                        "requested language does not match the synthesis voice",
                    ));
                }
                (voice, language)
            }
            Model::Pocket => match (voice, language) {
                ("" | POCKET_VOICE, "en" | "en-us" | "en-gb") => (POCKET_VOICE, "en"),
                _ => {
                    return Err(Error::Unsupported(
                        "Pocket accepts the configured English voice only",
                    ))
                }
            },
        };
        Ok(SessionVoice {
            model,
            voice: voice.into(),
            language: language.into(),
        })
    }

    fn capabilities(&self, model: Model) -> vox_tts::Result<&Capabilities> {
        match model {
            Model::Kokoro => Ok(self.kokoro),
            Model::Pocket => self.pocket.ok_or(Error::Unsupported(
                "Pocket needs a server-configured reference voice",
            )),
        }
    }

    fn model_name(&self, model: Model) -> vox_tts::Result<&'static str> {
        Ok(self.capabilities(model)?.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vox_tts::VoiceInfo;

    const KOKORO: Capabilities = Capabilities {
        model: "kokoro-tts:v1.0",
        sample_rate: 24_000,
        presets: &[VoiceInfo {
            id: "reader",
            language: "en-gb",
        }],
        default_voice: Some("reader"),
        reference_voice: false,
    };
    const POCKET: Capabilities = Capabilities {
        model: vox_tts::POCKET_MODEL,
        sample_rate: 24_000,
        presets: &[],
        default_voice: None,
        reference_voice: true,
    };

    #[test]
    fn switching_models_requires_an_appropriate_voice_and_preserves_session_defaults() {
        let catalog = VoiceCatalog {
            kokoro: &KOKORO,
            pocket: Some(&POCKET),
        };
        let default = catalog.select(Model::Kokoro, "", "", "en-gb").unwrap();
        assert_eq!(default.voice, "reader");
        assert!(catalog
            .reply(
                &default,
                ConversationResponseOutput {
                    model: Some(vox_tts::POCKET_MODEL.into()),
                    ..Default::default()
                }
            )
            .is_err());
        let (selected, effective) = catalog
            .reply(
                &default,
                ConversationResponseOutput {
                    model: Some(vox_tts::POCKET_MODEL.into()),
                    voice: Some("configured".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(effective.model.as_deref(), Some(POCKET.model));
        assert_eq!(effective.voice.as_deref(), Some("configured"));
        assert_eq!(effective.language.as_deref(), Some("en"));
        assert_eq!(
            catalog
                .reply(&selected, ConversationResponseOutput::default())
                .unwrap()
                .1,
            effective
        );
        let (_, effective) = catalog
            .reply(
                &selected,
                ConversationResponseOutput {
                    model: Some(KOKORO.model.into()),
                    voice: Some("reader".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(effective.voice.as_deref(), KOKORO.default_voice);
    }

    #[test]
    fn pocket_is_rejected_if_its_reference_was_not_configured() {
        let catalog = VoiceCatalog {
            kokoro: &KOKORO,
            pocket: None,
        };
        assert!(matches!(
            catalog.select(Model::Kokoro, POCKET.model, "", ""),
            Err(Error::Unsupported(_))
        ));
        assert!(catalog.select(Model::Kokoro, "", "", "").is_ok());
    }

    #[test]
    fn model_specific_voice_and_language_overrides_are_validated() {
        let catalog = VoiceCatalog {
            kokoro: &KOKORO,
            pocket: Some(&POCKET),
        };
        assert!(catalog
            .select(Model::Kokoro, KOKORO.model, "", "en-us")
            .is_err());
        assert!(catalog
            .select(Model::Kokoro, POCKET.model, "reader", "en")
            .is_err());
        assert!(catalog
            .select(Model::Kokoro, POCKET.model, "configured", "fr")
            .is_err());
        assert_eq!(
            catalog
                .select(Model::Kokoro, POCKET.model, "configured", "en-us")
                .unwrap()
                .language,
            "en"
        );
    }
}
