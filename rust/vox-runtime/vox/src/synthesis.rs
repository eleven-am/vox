//! Speech synthesis for every transport: the configured Kokoro and
//! Chatterbox engines, the voices they offer, and how a request's model,
//! voice and language become one synthesis.

mod catalog;
mod engine;
mod listing;
mod narration;
mod reply;
mod resolution;

use vox_tts::{Capabilities, Chatterbox, Error, GenerationParams, Kokoro, ReferenceVoice, Tts};

use crate::voices;

pub(crate) use narration::NarrationVoice;
pub(crate) use reply::{OpenedReply, ReplyOutput};

/// Reads a client's synthesis `params` object.
///
/// The known settings are `max_new_tokens` (an integer) and
/// `repetition_penalty` (a number); any other key or value type is invalid.
/// Each engine then checks whether it accepts the settings and their ranges.
pub(crate) fn generation_params(
    params: serde_json::Map<String, serde_json::Value>,
) -> vox_tts::Result<GenerationParams> {
    serde_json::from_value(serde_json::Value::Object(params))
        .map_err(|_| Error::Invalid("Unknown or invalid synthesis params"))
}

/// The synthesis engines the server runs: Kokoro always, Chatterbox with its
/// optional default reference voice, and the saved-voice store.
pub(crate) struct SynthesisModels {
    kokoro: Tts<Kokoro>,
    chatterbox: Option<(Tts<Chatterbox>, Option<ReferenceVoice>)>,
    voices: Option<voices::Store>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Model {
    Kokoro,
    Chatterbox,
}

/// The model, voice and language a conversation speaks with by default.
pub(crate) struct SessionVoice {
    model: Model,
    voice: String,
    language: String,
}

impl SessionVoice {
    /// The voice ID.
    pub(crate) fn name(&self) -> &str {
        &self.voice
    }
}

impl SynthesisModels {
    /// Combines the started engines and the optional voice store.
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

    /// The saved-voice store, available only when Chatterbox runs.
    pub(crate) fn voice_store(&self) -> Option<&voices::Store> {
        self.chatterbox.as_ref()?;
        self.voices.as_ref()
    }

    /// The Kokoro engine.
    pub(crate) fn kokoro(&self) -> &Tts<Kokoro> {
        &self.kokoro
    }

    /// The Chatterbox engine, when configured.
    pub(crate) fn chatterbox(&self) -> Option<&Tts<Chatterbox>> {
        self.chatterbox.as_ref().map(|(engine, _)| engine)
    }

    /// The capabilities of each configured engine, Kokoro first.
    pub(crate) fn configured_models(&self) -> impl Iterator<Item = &Capabilities> {
        std::iter::once(self.kokoro.capabilities()).chain(
            self.chatterbox
                .as_ref()
                .map(|(engine, _)| engine.capabilities()),
        )
    }

    /// Stops every engine's worker.
    pub(crate) fn shutdown(&self) {
        self.kokoro.shutdown();
        if let Some((tts, _)) = &self.chatterbox {
            tts.shutdown();
        }
    }
}
