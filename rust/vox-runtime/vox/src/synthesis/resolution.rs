//! Turning a selected voice into an engine and request, including the
//! Chatterbox reference audio it speaks with.

use vox_tts::{Error, GenerationParams, ReferenceVoice, Request, Usage, Voice};

use super::{
    catalog::CHATTERBOX_VOICE, engine::SynthesisEngine, Model, SessionVoice, SynthesisModels,
};
use crate::voices;

impl SynthesisModels {
    /// Selects a conversation's default voice and checks that a Chatterbox
    /// reference it names can be loaded.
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

    /// The model name a session voice speaks with.
    pub(crate) fn session_model(&self, voice: &SessionVoice) -> vox_tts::Result<String> {
        self.catalog().model_name(voice.model).map(str::to_owned)
    }

    /// The session voice for `voice` of `model` in `language`; an empty
    /// `model` means Kokoro. Fails for an unknown model or voice.
    pub(super) fn select_voice(
        &self,
        model: &str,
        voice: &str,
        language: &str,
    ) -> vox_tts::Result<SessionVoice> {
        self.catalog().select(Model::Kokoro, model, voice, language)
    }

    /// Resolves `selected` into its engine and request, then passes them to
    /// `open`, returning its result. Fails when the voice cannot be resolved.
    pub(super) async fn with_voice<T>(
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

    /// The engine that speaks `selected` and the request for it at `speed`
    /// with `generation`. Fails when Chatterbox is needed but unavailable or a
    /// saved voice cannot be read.
    pub(super) async fn resolve_engine(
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
}
