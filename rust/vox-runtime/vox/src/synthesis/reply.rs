//! Opening a conversation reply's streamed synthesis.

use vox_tts::{GenerationParams, Synthesis, TextInput, Usage};

use super::{SessionVoice, SynthesisModels};
use crate::grpc::wire::ConversationResponseOutput;

/// The model, voice, language, speed and generation settings a reply is
/// synthesized with.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ReplyOutput {
    /// The synthesis model name.
    pub model: &'static str,
    /// The voice ID.
    pub voice: String,
    /// The language the voice speaks.
    pub language: String,
    /// The speaking rate; 1.0 is normal.
    pub speed: f32,
    /// Engine generation settings.
    pub generation: GenerationParams,
}

/// A reply's open synthesis: text goes into `input`, audio comes out of
/// `audio`.
pub(crate) struct OpenedReply {
    /// The settings the reply is actually synthesized with.
    pub effective: ReplyOutput,
    /// The audio sample rate in Hz.
    pub sample_rate: u32,
    /// Where the reply's text is streamed.
    pub input: TextInput,
    /// The synthesized audio.
    pub audio: Synthesis,
}

impl SynthesisModels {
    /// Opens a reply with the session's `default` voice and the reply's
    /// `output` overrides. Fails for an override the engines cannot honour.
    pub(crate) async fn open_reply(
        &self,
        default: &SessionVoice,
        output: ConversationResponseOutput,
    ) -> vox_tts::Result<OpenedReply> {
        let (selected, effective) = self.catalog().reply(default, output)?;
        let sample_rate = self.catalog().capabilities(selected.model)?.sample_rate;
        let (input, audio) = self
            .with_voice(
                selected,
                Usage::Reply,
                effective.speed,
                effective.generation,
                |tts, request| tts.open(request),
            )
            .await?;
        Ok(OpenedReply {
            effective,
            sample_rate,
            input,
            audio,
        })
    }
}
