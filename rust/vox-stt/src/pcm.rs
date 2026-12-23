use sherpa_onnx::LinearResampler;

use crate::{Error, Result, SAMPLE_RATE};

pub(crate) struct PcmNormalizer {
    channels: usize,
    resampler: Option<LinearResampler>,
}

impl PcmNormalizer {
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

    pub(crate) fn normalize(&mut self, pcm: &[i16], end: bool) -> Vec<f32> {
        let scale = 32768.0 * self.channels as f32;
        let mono: Vec<f32> = pcm
            .chunks_exact(self.channels)
            .map(|frame| frame.iter().map(|sample| f32::from(*sample)).sum::<f32>() / scale)
            .collect();
        match &self.resampler {
            Some(resampler) => resampler.resample(&mono, end),
            None => mono,
        }
    }
}
