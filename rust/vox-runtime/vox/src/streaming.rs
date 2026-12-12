use std::time::Instant;

use opus::{Channels, Decoder};
use serde::Serialize;
use vox_stt::{LiveEvent, LiveFormat, LiveInput, LiveOutput, LiveSession};

use crate::{speech, Vox};

#[derive(Default, serde::Deserialize)]
#[serde(default)]
pub(crate) struct Config {
    pub sample_rate: u32,
    pub model: String,
    pub language: String,
    pub temperature: f32,
    pub partials: bool,
    pub include_word_timestamps: bool,
    pub speech_context: bool,
}

impl Config {
    pub fn open(self, vox: &Vox) -> Result<(Input, Output), speech::Error> {
        if !matches!(
            crate::models::canonical_name(&self.model),
            "" | speech::PARAKEET_MODEL
        ) {
            return Err(speech::Error::Invalid("Unsupported transcription model"));
        }
        if self.temperature != 0.0 {
            return Err(speech::Error::Invalid(
                "Parakeet supports only temperature=0",
            ));
        }
        if self.partials || self.include_word_timestamps || self.speech_context {
            return Err(speech::Error::Invalid(
                "Partials, word timestamps, and speech context are not available",
            ));
        }
        if !matches!(self.language.as_str(), "" | "en") {
            return Err(speech::Error::Invalid(
                "Explicit language hints are not available",
            ));
        }
        let rate = if self.sample_rate == 0 {
            vox_stt::SAMPLE_RATE
        } else {
            self.sample_rate
        };
        let LiveSession { input, output } = vox.stt.open_streaming(LiveFormat {
            sample_rate: rate,
            channels: 1,
        })?;
        Ok((
            Input {
                input,
                rate,
                opus: None,
            },
            Output {
                output,
                speech_stopped_at: None,
            },
        ))
    }
}

pub(crate) struct Input {
    input: LiveInput,
    rate: u32,
    opus: Option<OpusInput>,
}

impl Input {
    pub async fn pcm(&mut self, data: &[u8], rate: u32) -> Result<(), speech::Error> {
        if (rate != 0 && rate != self.rate)
            || data.len() % 2 != 0
            || data.len() > self.rate as usize * 4
        {
            return Err(speech::Error::Invalid(
                "Expected complete PCM16 frames at the configured sample rate",
            ));
        }
        let packet_bytes = (self.rate as usize / 5) * 2;
        for bytes in data.chunks(packet_bytes) {
            let samples: Vec<_> = bytes
                .chunks_exact(2)
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            self.input.send_pcm16(&samples).await?;
        }
        Ok(())
    }

    pub async fn opus(
        &mut self,
        data: &[u8],
        source_rate: u32,
        channels: u32,
    ) -> Result<(), speech::Error> {
        let source_rate = if source_rate == 0 {
            48_000
        } else {
            source_rate
        };
        let channels = if channels == 0 { 1 } else { channels };
        if data.is_empty()
            || data.len() > 1275
            || !matches!(source_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000)
            || !matches!(channels, 1 | 2)
        {
            return Err(speech::Error::Invalid(
                "Invalid Opus packet or configuration",
            ));
        }
        if self.opus.is_none() {
            self.opus = Some(OpusInput::new(self.rate, source_rate, channels)?);
        }
        let opus = self.opus.as_mut().unwrap();
        if (opus.source_rate, opus.channels) != (source_rate, channels) {
            return Err(speech::Error::Invalid("Opus stream format changed"));
        }
        let samples = opus.decode(data)?;
        self.input.send_pcm16(&samples).await?;
        Ok(())
    }

    pub async fn finish(self) -> Result<(), speech::Error> {
        self.input.finish().await.map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus::{Application, Encoder};

    #[test]
    fn opus_packets_decode_at_the_configured_pcm_rate() {
        let mut encoder = Encoder::new(48_000, Channels::Stereo, Application::Voip).unwrap();
        let stereo: Vec<_> = (0..960)
            .flat_map(|sample| {
                let value = (6000.0 * (sample as f32 * 0.1).sin()) as i16;
                [value, value]
            })
            .collect();
        let frame = encoder.encode_vec(&stereo, 1275).unwrap();
        let mut decoder = OpusInput::new(16_000, 48_000, 2).unwrap();
        let decoded = decoder.decode(&frame).unwrap();
        assert_eq!(decoded.len(), 320);
        assert!(decoded.iter().any(|sample| *sample != 0));
    }
}

struct OpusInput {
    decoder: Decoder,
    source_rate: u32,
    channels: u32,
    samples: Vec<i16>,
}

impl OpusInput {
    fn new(rate: u32, source_rate: u32, channels: u32) -> Result<Self, speech::Error> {
        let decoder = Decoder::new(rate, Channels::Mono).map_err(|_| {
            speech::Error::Invalid("Configure an Opus-compatible stream sample rate")
        })?;
        let samples = vec![0; rate as usize * 120 / 1000];
        Ok(Self {
            decoder,
            source_rate,
            channels,
            samples,
        })
    }

    fn decode(&mut self, data: &[u8]) -> Result<&[i16], speech::Error> {
        let count = self
            .decoder
            .decode(data, &mut self.samples, false)
            .map_err(|_| speech::Error::Invalid("Invalid Opus audio"))?;
        Ok(&self.samples[..count])
    }
}

pub(crate) struct Output {
    output: LiveOutput,
    speech_stopped_at: Option<Instant>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum Event {
    Ready,
    SpeechStarted {
        timestamp_ms: u32,
    },
    SpeechStopped {
        timestamp_ms: u32,
    },
    Transcript {
        text: String,
        is_partial: bool,
        start_ms: u32,
        end_ms: u32,
        audio_duration_ms: u32,
        processing_duration_ms: u32,
        model: &'static str,
    },
    Error {
        message: &'static str,
    },
    Done,
}

impl Output {
    pub async fn next(&mut self) -> Result<Option<Event>, speech::Error> {
        while let Some(event) = self.output.next_event().await? {
            let event = match event {
                LiveEvent::SpeechStarted { sample } => {
                    self.speech_stopped_at = None;
                    Event::SpeechStarted {
                        timestamp_ms: speech::sample_milliseconds(sample) as u32,
                    }
                }
                LiveEvent::SpeechStopped { sample } => {
                    self.speech_stopped_at = Some(Instant::now());
                    Event::SpeechStopped {
                        timestamp_ms: speech::sample_milliseconds(sample) as u32,
                    }
                }
                LiveEvent::Transcript(segment) => {
                    let start_ms = speech::sample_milliseconds(segment.start_sample) as u32;
                    let end_ms = speech::sample_milliseconds(segment.end_sample) as u32;
                    Event::Transcript {
                        text: segment.text,
                        is_partial: false,
                        start_ms,
                        end_ms,
                        audio_duration_ms: end_ms.saturating_sub(start_ms),
                        processing_duration_ms: self.speech_stopped_at.map_or(0, |stopped| {
                            u32::try_from(stopped.elapsed().as_millis()).unwrap_or(u32::MAX)
                        }),
                        model: speech::PARAKEET_MODEL,
                    }
                }
                LiveEvent::UtteranceInterrupted => Event::Error {
                    message: "Transcription was interrupted. Please repeat your turn.",
                },
                _ => continue,
            };
            return Ok(Some(event));
        }
        Ok(None)
    }
}
