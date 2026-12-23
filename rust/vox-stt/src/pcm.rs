//! Normalization of PCM16 input to the service's 16 kHz mono audio.

use sherpa_onnx::LinearResampler;
use vox_runtime::pcm::i16_to_f32;

use crate::{Error, Result, SAMPLE_RATE};

/// Converts interleaved PCM16 at one rate into 16 kHz mono audio.
pub(crate) struct PcmNormalizer {
    channels: usize,
    resampler: Option<LinearResampler>,
}

impl PcmNormalizer {
    /// A normalizer for `channels`-channel PCM at `rate` Hz.
    pub(crate) fn new(rate: u32, channels: usize) -> Result<Self> {
        let resampler = if rate != SAMPLE_RATE {
            Some(
                LinearResampler::create(rate as i32, SAMPLE_RATE as i32)
                    .ok_or_else(|| Error::Model("could not initialize audio resampling".into()))?,
            )
        } else {
            None
        };
        Ok(Self {
            channels,
            resampler,
        })
    }

    /// Downmixes and resamples `pcm`; `end` flushes the resampler.
    pub(crate) fn normalize(&mut self, pcm: &[i16], end: bool) -> Vec<f32> {
        let channels = self.channels as f32;
        let mono: Vec<f32> = pcm
            .chunks_exact(self.channels)
            .map(|frame| frame.iter().copied().map(i16_to_f32).sum::<f32>() / channels)
            .collect();
        match &self.resampler {
            Some(resampler) => resampler.resample(&mono, end),
            None => mono,
        }
    }
}
