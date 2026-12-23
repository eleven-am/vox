use std::sync::Arc;

use vox_tts::{
    Capabilities, Chatterbox, Error, GenerationParams, Kokoro, ReferenceVoice, Request, Synthesis,
    TextInput, Tts, Usage, Voice,
};

use crate::{grpc::wire::ConversationResponseOutput, models::Kind, voices, Vox};

const CHATTERBOX_VOICE: &str = "reference";

/// Reads a client's synthesis `params` object.
///
/// Only Python Vox's Chatterbox settings, `max_new_tokens` and
/// `repetition_penalty`, are known; any other key or a non-numeric value is
/// invalid. Each engine checks whether it accepts the settings and their ranges.
pub(crate) fn generation_params(
    params: serde_json::Map<String, serde_json::Value>,
) -> vox_tts::Result<GenerationParams> {
    serde_json::from_value(serde_json::Value::Object(params)).map_err(|_| {
        Error::Invalid("Synthesis params accept only numeric max_new_tokens and repetition_penalty")
    })
}

/// Encodes generation settings as the `params` reported back to clients.
pub(crate) fn generation_struct(generation: GenerationParams) -> prost_types::Struct {
    let number = |value: f64| prost_types::Value {
        kind: Some(prost_types::value::Kind::NumberValue(value)),
    };
    let fields = [
        ("max_new_tokens", generation.max_new_tokens.map(f64::from)),
        ("repetition_penalty", generation.repetition_penalty),
    ];
    prost_types::Struct {
        fields: fields
            .into_iter()
            .filter_map(|(name, value)| Some((name.to_owned(), number(value?))))
            .collect(),
    }
}

pub(crate) struct SynthesisModels {
    kokoro: Tts<Kokoro>,
    chatterbox: Option<(Tts<Chatterbox>, Option<ReferenceVoice>)>,
    voices: Option<voices::Store>,
}

impl Vox {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Model {
    Kokoro,
    Chatterbox,
}

pub(crate) struct SessionVoice {
    model: Model,
    voice: String,
    language: String,
}

impl SessionVoice {
    pub(crate) fn name(&self) -> &str {
        &self.voice
    }
}

pub(crate) struct OpenedReply {
    pub effective: ConversationResponseOutput,
    pub sample_rate: u32,
    pub input: TextInput,
    pub audio: Synthesis,
}

pub(crate) struct NarrationVoice<'a> {
    engine: SynthesisEngine<'a>,
    request: Arc<Request>,
    pub model: String,
    pub chunk_chars: usize,
}

impl NarrationVoice<'_> {
    pub(crate) fn synthesize(&self, text: String) -> vox_tts::Result<Synthesis> {
        self.engine.from_shared_text(self.request.clone(), text)
    }
}

impl SynthesisModels {
    pub(crate) fn new(
        kokoro: Tts<Kokoro>,
        chatterbox: Option<(Tts<Chatterbox>, Option<ReferenceVoice>)>,
        voices: Option<voices::Store>,
    ) -> Self {
        Self {
            kokoro,
            chatterbox,
            voices,
        }
    }

    pub(crate) fn voice_store(&self) -> Option<&voices::Store> {
        self.chatterbox.as_ref()?;
        self.voices.as_ref()
    }

    pub(crate) fn kokoro(&self) -> &Tts<Kokoro> {
        &self.kokoro
    }

    pub(crate) fn chatterbox(&self) -> Option<&Tts<Chatterbox>> {
        self.chatterbox.as_ref().map(|(engine, _)| engine)
    }

    pub(crate) fn configured_models(&self) -> impl Iterator<Item = &Capabilities> {
        std::iter::once(self.kokoro.capabilities()).chain(
            self.chatterbox
                .as_ref()
                .map(|(engine, _)| engine.capabilities()),
        )
    }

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

    pub(crate) fn shutdown(&self) {
        self.kokoro.shutdown();
        if let Some((tts, _)) = &self.chatterbox {
            tts.shutdown();
        }
    }

    pub(crate) async fn session_voice(
        &self,
        model: &str,
        voice: &str,
        language: &str,
    ) -> vox_tts::Result<SessionVoice> {
        let selected = self.select_voice(model, voice, language)?;
        if selected.model == Model::Chatterbox {
            self.chatterbox_reference(&selected.voice).await?;
        }
        Ok(selected)
    }

    pub(crate) fn session_model(&self, voice: &SessionVoice) -> vox_tts::Result<String> {
        self.catalog().model_name(voice.model).map(str::to_owned)
    }

    fn select_voice(
        &self,
        model: &str,
        voice: &str,
        language: &str,
    ) -> vox_tts::Result<SessionVoice> {
        self.catalog().select(Model::Kokoro, model, voice, language)
    }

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

    pub(crate) async fn open_reply(
        &self,
        default: &SessionVoice,
        output: ConversationResponseOutput,
    ) -> vox_tts::Result<OpenedReply> {
        let (selected, effective) = self.catalog().reply(default, output)?;
        let speed = effective.speed.unwrap_or(1.0);
        let generation = generation_params(crate::grpc::struct_json_map(
            effective.params.clone().unwrap_or_default(),
        ))?;
        let sample_rate = self.catalog().capabilities(selected.model)?.sample_rate;
        let (input, audio) = self
            .with_voice(selected, Usage::Reply, speed, generation, |tts, request| {
                tts.open(request)
            })
            .await?;
        Ok(OpenedReply {
            effective,
            sample_rate,
            input,
            audio,
        })
    }

    pub(crate) async fn from_article(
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
            |engine, request| engine.from_text(request, text),
        )
        .await
    }

    async fn with_voice<T>(
        &self,
        selected: SessionVoice,
        usage: Usage,
        speed: f32,
        generation: GenerationParams,
        open: impl FnOnce(SynthesisEngine<'_>, Request) -> vox_tts::Result<T>,
    ) -> vox_tts::Result<T> {
        let (engine, request) = self
            .resolve_engine(selected, usage, speed, generation)
            .await?;
        open(engine, request)
    }

    async fn resolve_engine(
        &self,
        selected: SessionVoice,
        usage: Usage,
        speed: f32,
        generation: GenerationParams,
    ) -> vox_tts::Result<(SynthesisEngine<'_>, Request)> {
        let (engine, voice) = match selected.model {
            Model::Kokoro => (
                SynthesisEngine::Kokoro(&self.kokoro),
                Voice::Preset(selected.voice),
            ),
            Model::Chatterbox => {
                let (tts, _) = self
                    .chatterbox
                    .as_ref()
                    .ok_or(Error::Unsupported("Chatterbox is not configured"))?;
                (
                    SynthesisEngine::Chatterbox(tts),
                    Voice::Reference(self.chatterbox_reference(&selected.voice).await?),
                )
            }
        };
        Ok((
            engine,
            Request {
                usage,
                voice,
                speed,
                language: Some(selected.language),
                generation,
            },
        ))
    }

    async fn chatterbox_reference(&self, voice: &str) -> vox_tts::Result<ReferenceVoice> {
        if voice == CHATTERBOX_VOICE {
            return self
                .chatterbox
                .as_ref()
                .and_then(|(_, reference)| reference.clone())
                .ok_or(Error::Invalid(
                    "Chatterbox needs a voice ID or a configured default",
                ));
        }
        let store = self
            .voice_store()
            .ok_or(Error::Unsupported("Voice storage is not configured"))?;
        store.reference(voice).await.map_err(|error| match error {
            voices::Error::Missing => Error::Invalid("Unknown Chatterbox voice ID"),
            voices::Error::Busy => Error::Busy,
            _ => Error::Model("Chatterbox voice storage is unavailable".into()),
        })
    }

    fn catalog(&self) -> VoiceCatalog<'_> {
        VoiceCatalog {
            kokoro: self.kokoro.capabilities(),
            chatterbox: self.chatterbox.as_ref().map(|(tts, _)| tts.capabilities()),
        }
    }
}

enum SynthesisEngine<'a> {
    Kokoro(&'a Tts<Kokoro>),
    Chatterbox(&'a Tts<Chatterbox>),
}

impl SynthesisEngine<'_> {
    fn from_shared_text(&self, request: Arc<Request>, text: String) -> vox_tts::Result<Synthesis> {
        match self {
            Self::Kokoro(tts) => tts.from_shared_text(request, text),
            Self::Chatterbox(tts) => tts.from_shared_text(request, text),
        }
    }
    fn validate(&self, request: &Request) -> vox_tts::Result<()> {
        match self {
            Self::Kokoro(tts) => tts.validate(request),
            Self::Chatterbox(tts) => tts.validate(request),
        }
    }
    fn open(self, request: Request) -> vox_tts::Result<(TextInput, Synthesis)> {
        match self {
            Self::Kokoro(tts) => tts.open(request),
            Self::Chatterbox(tts) => tts.open(request),
        }
    }

    fn from_text(&self, request: Request, text: String) -> vox_tts::Result<Synthesis> {
        match self {
            Self::Kokoro(tts) => tts.from_text(request, text),
            Self::Chatterbox(tts) => tts.from_text(request, text),
        }
    }
}

struct VoiceCatalog<'a> {
    kokoro: &'a Capabilities,
    chatterbox: Option<&'a Capabilities>,
}

impl VoiceCatalog<'_> {
    fn reply(
        &self,
        default: &SessionVoice,
        output: ConversationResponseOutput,
    ) -> vox_tts::Result<(SessionVoice, ConversationResponseOutput)> {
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
        let effective = ConversationResponseOutput {
            model: Some(self.model_name(selected.model)?.into()),
            voice: Some(selected.voice.clone()),
            language: Some(selected.language.clone()),
            speed: Some(output.speed.unwrap_or(1.0)),
            params: Some(generation_struct(generation)),
        };
        Ok((selected, effective))
    }

    /// Resolves the model, voice and language used for one synthesis.
    ///
    /// Language tags are compared without regard to case. On an English voice an
    /// empty tag or `en` keeps generic English and any other English tag selects
    /// the voice's own dialect. A voice in another language defaults to its own
    /// language and accepts that language with or without a region, such as
    /// `pt-br`; any other tag is rejected.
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
            vox_tts::CHATTERBOX_MODEL => Model::Chatterbox,
            _ => return Err(Error::Unsupported("unknown synthesis model")),
        };
        let capabilities = self.capabilities(model)?;
        let language = language.trim().to_ascii_lowercase();
        let english = matches!(language.as_str(), "" | "en") || language.starts_with("en-");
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
                let english_voice = preset.language.starts_with("en");
                let language = match language.as_str() {
                    "" | "en" if english_voice => "en",
                    "" => preset.language,
                    _ if english && english_voice => preset.language,
                    requested
                        if requested == preset.language
                            || requested.split('-').next() == Some(preset.language) =>
                    {
                        preset.language
                    }
                    _ => {
                        return Err(Error::Unsupported(
                            "requested language does not match the synthesis voice",
                        ))
                    }
                };
                (voice, language)
            }
            Model::Chatterbox => {
                if !english {
                    return Err(Error::Unsupported("Chatterbox supports English text only"));
                }
                let voice = if voice.is_empty() {
                    CHATTERBOX_VOICE
                } else {
                    voice
                };
                if voice != CHATTERBOX_VOICE && !voices::valid_id(voice) {
                    return Err(Error::Invalid("Unknown Chatterbox voice ID"));
                }
                (voice, "en")
            }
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
            Model::Chatterbox => self
                .chatterbox
                .ok_or(Error::Unsupported("Chatterbox is not configured")),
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
        presets: &[
            VoiceInfo {
                id: "reader",
                language: "en-gb",
                gender: Some("female"),
            },
            VoiceInfo {
                id: "lectora",
                language: "es",
                gender: Some("female"),
            },
        ],
        default_voice: Some("reader"),
        reference_voice: false,
    };
    const CHATTERBOX: Capabilities = Capabilities {
        model: vox_tts::CHATTERBOX_MODEL,
        sample_rate: 24_000,
        presets: &[],
        default_voice: None,
        reference_voice: true,
    };

    #[test]
    fn switching_models_requires_an_appropriate_voice_and_preserves_session_defaults() {
        let catalog = VoiceCatalog {
            kokoro: &KOKORO,
            chatterbox: Some(&CHATTERBOX),
        };
        let default = catalog.select(Model::Kokoro, "", "", "en-gb").unwrap();
        assert_eq!(default.voice, "reader");
        let (_, implicit) = catalog
            .reply(
                &default,
                ConversationResponseOutput {
                    model: Some(vox_tts::CHATTERBOX_MODEL.into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(implicit.voice.as_deref(), Some("reference"));
        let (selected, effective) = catalog
            .reply(
                &default,
                ConversationResponseOutput {
                    model: Some(vox_tts::CHATTERBOX_MODEL.into()),
                    voice: Some("reference".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(effective.model.as_deref(), Some(CHATTERBOX.model));
        assert_eq!(effective.voice.as_deref(), Some("reference"));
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
    fn non_english_voices_default_to_their_language_and_accept_regional_tags() {
        let catalog = VoiceCatalog {
            kokoro: &KOKORO,
            chatterbox: None,
        };
        for requested in ["", "es", "ES-es"] {
            let selected = catalog
                .select(Model::Kokoro, "", "lectora", requested)
                .unwrap();
            assert_eq!(selected.language, "es");
        }
        for requested in ["en", "fr"] {
            assert!(catalog
                .select(Model::Kokoro, "", "lectora", requested)
                .is_err());
        }
    }

    #[test]
    fn reply_params_accept_only_chatterbox_generation_settings_and_are_echoed() {
        let catalog = VoiceCatalog {
            kokoro: &KOKORO,
            chatterbox: Some(&CHATTERBOX),
        };
        let default = catalog.select(Model::Kokoro, "", "", "en").unwrap();
        let requested = generation_struct(GenerationParams {
            max_new_tokens: Some(512),
            repetition_penalty: Some(1.5),
        });
        let (_, effective) = catalog
            .reply(
                &default,
                ConversationResponseOutput {
                    model: Some(vox_tts::CHATTERBOX_MODEL.into()),
                    params: Some(requested.clone()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(effective.params, Some(requested));
        let unknown = serde_json::json!({"temperature": 0.5});
        let serde_json::Value::Object(unknown) = unknown else {
            unreachable!()
        };
        assert!(matches!(generation_params(unknown), Err(Error::Invalid(_))));
        let text = serde_json::json!({"max_new_tokens": "many"});
        let serde_json::Value::Object(text) = text else {
            unreachable!()
        };
        assert!(matches!(generation_params(text), Err(Error::Invalid(_))));
    }

    #[test]
    fn chatterbox_is_rejected_if_its_reference_was_not_configured() {
        let catalog = VoiceCatalog {
            kokoro: &KOKORO,
            chatterbox: None,
        };
        assert!(matches!(
            catalog.select(Model::Kokoro, CHATTERBOX.model, "", ""),
            Err(Error::Unsupported(_))
        ));
        assert!(catalog.select(Model::Kokoro, "", "", "").is_ok());
    }

    #[test]
    fn model_specific_voice_and_language_overrides_are_validated() {
        let catalog = VoiceCatalog {
            kokoro: &KOKORO,
            chatterbox: Some(&CHATTERBOX),
        };
        for tag in ["en-us", "EN-US", "en-GB"] {
            assert_eq!(
                catalog
                    .select(Model::Kokoro, KOKORO.model, "", tag)
                    .unwrap()
                    .language,
                "en-gb"
            );
        }
        assert!(catalog
            .select(Model::Kokoro, KOKORO.model, "", "fr")
            .is_err());
        assert!(catalog
            .select(Model::Kokoro, CHATTERBOX.model, "reader", "en")
            .is_err());
        assert!(catalog
            .select(Model::Kokoro, CHATTERBOX.model, "reference", "fr")
            .is_err());
        for tag in ["en-us", "EN-US", "en"] {
            assert_eq!(
                catalog
                    .select(Model::Kokoro, CHATTERBOX.model, "reference", tag)
                    .unwrap()
                    .language,
                "en"
            );
        }
    }
}
