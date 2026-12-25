//! One configured synthesis engine, whichever model it runs.

use std::sync::Arc;

use vox_tts::{Chatterbox, Kokoro, Request, Synthesis, TextInput, Tts};

/// A borrowed Kokoro or Chatterbox engine.
pub(super) enum SynthesisEngine<'a> {
    /// The Kokoro engine.
    Kokoro(&'a Tts<Kokoro>),
    /// The Chatterbox engine.
    Chatterbox(&'a Tts<Chatterbox>),
}

impl SynthesisEngine<'_> {
    /// Synthesizes `text` with a request shared across chunks.
    pub(super) fn synthesize_shared_text(
        &self,
        request: Arc<Request>,
        text: String,
    ) -> vox_tts::Result<Synthesis> {
        match self {
            Self::Kokoro(tts) => tts.synthesize_shared_text(request, text),
            Self::Chatterbox(tts) => tts.synthesize_shared_text(request, text),
        }
    }

    /// Checks that the engine accepts `request`.
    pub(super) fn validate(&self, request: &Request) -> vox_tts::Result<()> {
        match self {
            Self::Kokoro(tts) => tts.validate(request),
            Self::Chatterbox(tts) => tts.validate(request),
        }
    }

    /// Opens a synthesis fed with streamed text.
    pub(super) fn open(self, request: Request) -> vox_tts::Result<(TextInput, Synthesis)> {
        match self {
            Self::Kokoro(tts) => tts.open(request),
            Self::Chatterbox(tts) => tts.open(request),
        }
    }

    /// Synthesizes the whole of `text`.
    pub(super) fn synthesize_text(
        &self,
        request: Request,
        text: String,
    ) -> vox_tts::Result<Synthesis> {
        match self {
            Self::Kokoro(tts) => tts.synthesize_text(request, text),
            Self::Chatterbox(tts) => tts.synthesize_text(request, text),
        }
    }
}
