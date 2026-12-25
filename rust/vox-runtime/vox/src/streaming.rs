//! Live transcription for the realtime WebSocket and gRPC streams: the
//! stream configuration, its audio input, and the events it produces.

mod events;
mod input;
mod output;
mod partial;

use std::sync::Arc;

use vox_stt::{LiveFormat, LiveSession, PartialCadence, StreamingOptions};

pub(crate) use self::{events::Event, input::Input, output::Output};
use crate::{speech, Vox};

/// The client's stream configuration; absent fields take their defaults.
#[derive(Default, serde::Deserialize)]
#[serde(default)]
pub(crate) struct Config {
    /// The PCM sample rate, or 0 for 16 kHz.
    pub sample_rate: u32,
    /// The requested recognition model.
    pub model: String,
    /// The transcript language, or empty for English.
    pub language: String,
    /// The requested sampling temperature.
    pub temperature: f32,
    /// Whether to emit rolling partial transcripts.
    pub partials: bool,
    /// The audio window of each partial, in milliseconds.
    pub partial_window_ms: u32,
    /// How often a partial is produced, in milliseconds.
    pub partial_stride_ms: u32,
    /// Whether transcripts carry word timings.
    pub include_word_timestamps: bool,
    /// Whether final transcripts carry speech context.
    pub speech_context: bool,
}

impl Config {
    /// The PCM sample rate of the stream.
    pub(crate) fn pcm_rate(&self) -> u32 {
        if self.sample_rate == 0 {
            vox_stt::SAMPLE_RATE
        } else {
            self.sample_rate
        }
    }

    /// Opens the stream on the recognizer, failing for an invalid model,
    /// temperature or partial cadence, or when no recognizer is free.
    pub(crate) fn open(self, vox: &Arc<Vox>) -> Result<(Input, Output), speech::Error> {
        vox.validate_recognition(&self.model, self.temperature)?;
        let partials = self
            .partials
            .then(|| {
                PartialCadence::from_milliseconds(self.partial_window_ms, self.partial_stride_ms)
            })
            .transpose()
            .map_err(|_| {
                speech::Error::Invalid("Partial window and stride must be 250–10000 ms")
            })?;
        let rate = self.pcm_rate();
        let LiveSession { input, output } = vox.stt.open_streaming(
            LiveFormat {
                sample_rate: rate,
                channels: 1,
            },
            StreamingOptions {
                word_timestamps: self.include_word_timestamps,
                capture_context: self.speech_context && vox.speech_context.is_some(),
                partials,
            },
        )?;
        let language = if self.language.is_empty() {
            "en".into()
        } else {
            self.language
        };
        Ok((
            Input::new(input, rate),
            Output::new(
                output,
                vox.clone(),
                language,
                self.include_word_timestamps,
                self.speech_context,
            ),
        ))
    }
}

/// The sample rate of one PCM frame, which may override the configured rate;
/// fails unless it is whole PCM16 samples at 8–48 kHz and at most two
/// seconds long. An empty frame keeps the configured rate.
pub(crate) fn validate_pcm_frame(
    configured_rate: u32,
    frame_rate: u32,
    bytes: usize,
) -> Result<u32, speech::Error> {
    let rate = if frame_rate == 0 {
        configured_rate
    } else {
        frame_rate
    };
    if bytes == 0 {
        return Ok(configured_rate);
    }
    if !(8_000..=48_000).contains(&rate) || !bytes.is_multiple_of(2) || bytes > rate as usize * 4 {
        return Err(speech::Error::Invalid(
            "Expected complete PCM16 frames at 8–48 kHz, at most two seconds per message",
        ));
    }
    Ok(rate)
}
