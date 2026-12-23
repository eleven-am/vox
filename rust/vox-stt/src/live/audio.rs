//! Turning every kind of input packet into one continuous 16 kHz mono stream.

use super::{io::Input, session::LiveFormat};
use crate::{pcm::PcmNormalizer, Result};

/// Normalizes PCM and encoded packets in arrival order.
///
/// A change of PCM rate or a switch to encoded audio first flushes the
/// resampler's tail, so no audio is lost or reordered at the change.
pub(super) struct LiveAudio {
    channels: u8,
    pcm: Option<(u32, PcmNormalizer)>,
}

impl LiveAudio {
    pub(super) fn new(format: LiveFormat) -> Result<Self> {
        Ok(Self {
            channels: format.channels,
            pcm: Some((format.sample_rate, format.normalizer()?)),
        })
    }

    /// Returns the 16 kHz mono audio this packet completes.
    pub(super) fn accept(&mut self, input: Input) -> Result<Vec<f32>> {
        match input {
            Input::Pcm { values, rate } => self.normalize_pcm(&values, rate),
            Input::Normalized(samples) => {
                let mut tail = self.flush_pcm();
                if tail.is_empty() {
                    return Ok(samples);
                }
                tail.extend(samples);
                Ok(tail)
            }
            Input::End => Ok(self.flush_pcm()),
        }
    }

    fn normalize_pcm(&mut self, values: &[i16], rate: u32) -> Result<Vec<f32>> {
        if let Some((active_rate, normalizer)) = &mut self.pcm {
            if *active_rate == rate {
                return Ok(normalizer.normalize(values, false));
            }
        }
        let mut next = PcmNormalizer::new(rate, usize::from(self.channels))?;
        let mut samples = self.flush_pcm();
        samples.extend(next.normalize(values, false));
        self.pcm = Some((rate, next));
        Ok(samples)
    }

    fn flush_pcm(&mut self) -> Vec<f32> {
        self.pcm
            .take()
            .map(|(_, mut pcm)| pcm.normalize(&[], true))
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_rate_and_encoding_emits_the_complete_audio_in_order() {
        let mut audio = LiveAudio::new(LiveFormat {
            sample_rate: 48_000,
            channels: 1,
        })
        .unwrap();
        let first = vec![12_000; 960];
        let encoded = vec![0.1; 352];
        let second = vec![-9_000; 480];
        let third = vec![6_000; 960];
        let mut actual = Vec::new();
        for packet in [
            Input::Pcm {
                values: first[..480].to_vec(),
                rate: 48_000,
            },
            Input::Pcm {
                values: first[480..].to_vec(),
                rate: 48_000,
            },
            Input::Normalized(encoded.clone()),
            Input::Pcm {
                values: second.clone(),
                rate: 24_000,
            },
            Input::Pcm {
                values: third.clone(),
                rate: 48_000,
            },
            Input::End,
        ] {
            actual.extend(audio.accept(packet).unwrap());
        }
        let mut expected = PcmNormalizer::new(48_000, 1)
            .unwrap()
            .normalize(&first, true);
        expected.extend(encoded);
        expected.extend(
            PcmNormalizer::new(24_000, 1)
                .unwrap()
                .normalize(&second, true),
        );
        expected.extend(
            PcmNormalizer::new(48_000, 1)
                .unwrap()
                .normalize(&third, true),
        );
        assert_eq!(actual.len(), 320 + 352 + 320 + 320);
        assert_eq!(actual.len(), expected.len());
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(sample, expected)| (sample - expected).abs() < 1e-6));
    }
}
