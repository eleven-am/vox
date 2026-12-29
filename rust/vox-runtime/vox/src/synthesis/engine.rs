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
    /// WebSocket narration shares a request across chunks and fails promptly on interruption.
    pub(super) fn synthesize_narration(
        &self,
        request: Arc<Request>,
        text: String,
    ) -> vox_tts::Result<Synthesis> {
        match self {
            Self::Kokoro(tts) => tts.synthesize_narration(request, text),
            Self::Chatterbox(tts) => tts.synthesize_narration(request, text),
        }
    }

    /// Checks that the engine accepts `request`.
    pub(super) fn validate(&self, request: &Request) -> vox_tts::Result<()> {
        match self {
            Self::Kokoro(tts) => tts.validate(request),
            Self::Chatterbox(tts) => tts.validate(request),
        }
    }

    /// Converse and RTC feed text directly and never replay interrupted speech.
    pub(super) fn open(self, request: Request) -> vox_tts::Result<(TextInput, Synthesis)> {
        match self {
            Self::Kokoro(tts) => tts.open(request),
            Self::Chatterbox(tts) => tts.open(request),
        }
    }

    /// HTTP speech and gRPC Synthesize recover unpublished Kokoro article pieces.
    pub(super) fn synthesize_article(
        &self,
        request: Request,
        text: String,
    ) -> vox_tts::Result<Synthesis> {
        match self {
            Self::Kokoro(tts) => tts.synthesize_article(request, text),
            Self::Chatterbox(tts) => tts.synthesize_text(request, text),
        }
    }
}
