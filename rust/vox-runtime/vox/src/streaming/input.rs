//! The audio input of a live stream: encoded recordings, PCM16 frames and
//! Opus packets.

use opus::{Channels, Decoder};
use vox_stt::{LiveInput, RecordingFormat};

use super::validate_pcm_frame;
use crate::speech;

/// Sends client audio to the live recognizer.
pub(crate) struct Input {
    input: LiveInput,
    rate: u32,
    opus: Option<OpusInput>,
}

impl Input {
    /// An input at the configured PCM `rate`.
    pub(super) fn new(input: LiveInput, rate: u32) -> Self {
        Self {
            input,
            rate,
            opus: None,
        }
    }

    /// Sends encoded audio; `hint` names its container, or is empty to detect it.
    pub(crate) async fn encoded(&mut self, data: &[u8], hint: &str) -> Result<(), speech::Error> {
        let format = if hint.trim().is_empty() {
            None
        } else {
            Some(
                RecordingFormat::from_hint(hint)
                    .ok_or(speech::Error::Invalid("Unsupported encoded audio format"))?,
            )
        };
        self.input
            .send_encoded(data, format)
            .await
            .map_err(Into::into)
    }

    /// Sends PCM16 little-endian audio at `rate`, or the configured rate when 0.
    pub(crate) async fn pcm(&mut self, data: &[u8], rate: u32) -> Result<(), speech::Error> {
        let rate = validate_pcm_frame(self.rate, rate, data.len())?;
        let packet_bytes = (rate as usize / 5) * 2;
        for bytes in data.chunks(packet_bytes) {
            let samples: Vec<_> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            self.input.send_pcm16_at_rate(&samples, rate).await?;
        }
        Ok(())
    }

    /// Decodes one Opus packet and sends it; the source rate and channels
    /// default to 48 kHz mono and must not change within the stream.
    pub(crate) async fn opus(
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
            self.opus = Some(OpusInput::new(source_rate, channels)?);
        }
        let opus = self.opus.as_mut().unwrap();
        if (opus.source_rate, opus.channels) != (source_rate, channels) {
            return Err(speech::Error::Invalid("Opus stream format changed"));
        }
        let samples = opus.decode(data)?;
        self.input
            .send_pcm16_at_rate(samples, vox_stt::SAMPLE_RATE)
            .await?;
        Ok(())
    }

    /// Ends the input; the recognizer finishes the last utterance.
    pub(crate) async fn finish(self) -> Result<(), speech::Error> {
        self.input.finish().await.map_err(Into::into)
    }
}

struct OpusInput {
    decoder: Decoder,
    source_rate: u32,
    channels: u32,
    samples: Vec<i16>,
}

impl OpusInput {
    fn new(source_rate: u32, channels: u32) -> Result<Self, speech::Error> {
        let decoder = Decoder::new(vox_stt::SAMPLE_RATE, Channels::Mono)
            .map_err(|_| speech::Error::Internal)?;
        let samples = vec![0; vox_stt::SAMPLE_RATE as usize * 120 / 1000];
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

#[cfg(test)]
mod tests {
    use opus::{Application, Encoder};

    use super::*;

    #[test]
    fn opus_packets_decode_directly_at_the_recognition_rate() {
        let mut encoder = Encoder::new(48_000, Channels::Stereo, Application::Voip).unwrap();
        let stereo: Vec<_> = (0..960)
            .flat_map(|sample| {
                let value = (6000.0 * (sample as f32 * 0.1).sin()) as i16;
                [value, value]
            })
            .collect();
        let frame = encoder.encode_vec(&stereo, 1275).unwrap();
        let mut decoder = OpusInput::new(48_000, 2).unwrap();
        let decoded = decoder.decode(&frame).unwrap();
        assert_eq!(decoded.len(), 320);
        assert!(decoded.iter().any(|sample| *sample != 0));
    }
}
