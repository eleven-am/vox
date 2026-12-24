//! The audio of one analysis: where it sits in its stream and its samples.

use std::io;

use vox_stt::{ContextAudio, RecordingContextAudio};

use super::{reduce::Audio, sample_time::SAMPLE_RATE};

/// Turn audio from a live stream, or a whole recording.
pub(super) enum AnalysisAudio {
    Live(ContextAudio),
    Recording(RecordingContextAudio),
}

impl AnalysisAudio {
    /// Where the audio starts in its stream and how long it is, with the
    /// duration rounded up to a whole millisecond.
    pub(super) fn timing(&self) -> Audio {
        let (start, samples) = match self {
            Self::Live(audio) => (audio.start_sample, audio.pcm.len() as u64),
            Self::Recording(audio) => (0, audio.samples()),
        };
        let rate = SAMPLE_RATE as u64;
        Audio {
            offset_ms: start.saturating_mul(1000) / rate,
            duration_ms: samples.saturating_mul(1000).div_ceil(rate),
        }
    }

    /// The audio as 16 kHz mono samples in `-1.0..=1.0`; reads a recording's
    /// file, so call it off the async runtime.
    pub(super) fn into_samples(self) -> io::Result<Vec<f32>> {
        match self {
            Self::Live(audio) => Ok(audio.pcm.into_iter().map(pcm_sample).collect()),
            Self::Recording(audio) => hound::WavReader::open(audio.path())
                .map_err(io::Error::other)?
                .samples::<i16>()
                .map(|sample| sample.map(pcm_sample).map_err(io::Error::other))
                .collect(),
        }
    }
}

fn pcm_sample(sample: i16) -> f32 {
    f32::from(sample) / 32768.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_audio_starts_at_its_session_sample_and_spans_whole_milliseconds() {
        let audio = AnalysisAudio::Live(ContextAudio {
            start_sample: 16_000,
            pcm: vec![0; 24],
        });
        let timing = audio.timing();
        assert_eq!((timing.offset_ms, timing.duration_ms), (1000, 2));
    }

    #[test]
    fn live_samples_scale_to_the_unit_range() {
        let audio = AnalysisAudio::Live(ContextAudio {
            start_sample: 0,
            pcm: vec![i16::MIN, 0, 16_384],
        });
        assert_eq!(audio.into_samples().unwrap(), [-1.0, 0.0, 0.5]);
    }
}
