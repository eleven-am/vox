//! A reply without a synthesis worker, for tests of its state.

use tokio::time::Instant;

use super::{Identity, Response};
use crate::synthesis::ReplyOutput;

/// A reply whose generated text is `text`, at 24 kHz with no audio sent yet.
pub(super) fn response_with_text(text: &str) -> Response {
    Response {
        id: Identity {
            response: "r1".into(),
            generation: "g1".into(),
        },
        output: ReplyOutput {
            model: "kokoro-tts:v1.0",
            voice: "af_heart".into(),
            language: "en".into(),
            speed: 1.0,
            generation: Default::default(),
        },
        interruptible: true,
        candidate: None,
        text: None,
        worker: tokio::spawn(async {}),
        generated: text.into(),
        sequence: 0,
        audio_rate: 24_000,
        synthesis_rate: 24_000,
        resampler: None,
        next_audio: Instant::now(),
        synthesis_done: false,
    }
}
