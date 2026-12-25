//! Turns a recording stream's frames into normalized 16 kHz samples.

use std::sync::Arc;

use tokio::sync::OwnedSemaphorePermit;

use super::RecordingStreamFormat;
use crate::{
    pcm::PcmNormalizer,
    recording::{decode_audio_chunk, normalize_encoded},
    Error, RecordingFormat, Result, SAMPLE_RATE,
};

const MAX_FRAME_SAMPLES: usize = 120 * SAMPLE_RATE as usize;

/// The decoder for one stream's frames.
pub(super) enum Input {
    Pcm16 {
        rate: u32,
        normalizer: PcmNormalizer,
    },
    Encoded(RecordingFormat),
}

impl Input {
    /// Fails for PCM outside 8 to 192 kHz.
    pub(super) fn new(format: RecordingStreamFormat) -> Result<Self> {
        match format {
            RecordingStreamFormat::Pcm16(rate) if (8_000..=192_000).contains(&rate) => {
                Ok(Self::Pcm16 {
                    rate,
                    normalizer: PcmNormalizer::new(rate, 1)?,
                })
            }
            RecordingStreamFormat::Pcm16(_) => {
                Err(Error::InvalidAudio("expected mono PCM at 8–192 kHz"))
            }
            RecordingStreamFormat::Encoded(format) => Ok(Self::Encoded(format)),
        }
    }

    /// Decodes one frame of at most two minutes. An encoded frame is decoded
    /// by ffmpeg while holding `slot` and peak-normalized.
    pub(super) async fn decode(
        &mut self,
        data: &[u8],
        slot: Arc<OwnedSemaphorePermit>,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Pcm16 { rate, normalizer } => {
                if !data.len().is_multiple_of(2) {
                    return Err(Error::InvalidAudio(
                        "expected complete PCM16 samples in each frame",
                    ));
                }
                if data.len() / 2 > MAX_FRAME_SAMPLES / SAMPLE_RATE as usize * *rate as usize {
                    return Err(Error::InvalidAudio("PCM frame exceeds its duration limit"));
                }
                let pcm: Vec<_> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| i16::from_le_bytes(*pair))
                    .collect();
                Ok(normalizer.normalize(&pcm, false))
            }
            Self::Encoded(format) => {
                let mut samples =
                    decode_audio_chunk(data, slot, Some(*format), MAX_FRAME_SAMPLES).await?;
                normalize_encoded(&mut samples);
                Ok(samples)
            }
        }
    }

    /// The samples PCM resampling still holds at the end of the stream.
    pub(super) fn flush(&mut self) -> Vec<f32> {
        match self {
            Self::Pcm16 { normalizer, .. } => normalizer.normalize(&[], true),
            Self::Encoded(_) => Vec::new(),
        }
    }
}
