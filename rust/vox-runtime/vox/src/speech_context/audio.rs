//! The audio of one analysis: where it sits in its stream and its samples.

use std::io;

use vox_stt::{ContextAudio, RecordingContextAudio};

use super::reduce::Audio;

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
        let rate = u64::from(vox_stt::SAMPLE_RATE);
        Audio {
            offset_ms: start.saturating_mul(1000) / rate,
            duration_ms: samples.saturating_mul(1000).div_ceil(rate),
        }
    }

    /// The audio as 16 kHz mono samples in `-1.0..=1.0`; reads a recording's
    /// file, so call it off the async runtime. Fails when a recording is not
    /// a 16 kHz mono 16-bit WAV.
    pub(super) fn into_samples(self) -> io::Result<Vec<f32>> {
        match self {
            Self::Live(audio) => Ok(audio.pcm.into_iter().map(pcm_sample).collect()),
            Self::Recording(audio) => {
                let mut reader = hound::WavReader::open(audio.path()).map_err(io::Error::other)?;
                require_recording_format(reader.spec())?;
                reader
                    .samples::<i16>()
                    .map(|sample| sample.map(pcm_sample).map_err(io::Error::other))
                    .collect()
            }
        }
    }
}

fn require_recording_format(spec: hound::WavSpec) -> io::Result<()> {
    let expected = hound::WavSpec {
        channels: 1,
        sample_rate: vox_stt::SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    if spec == expected {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "recording audio is {} Hz, {} channels, {}-bit {:?}; expected 16 kHz mono 16-bit integer PCM",
            spec.sample_rate, spec.channels, spec.bits_per_sample, spec.sample_format
        )))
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
    fn a_recording_in_another_format_is_rejected() {
        let wrong = |channels, sample_rate| hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        assert!(require_recording_format(wrong(1, 16_000)).is_ok());
        assert!(require_recording_format(wrong(2, 16_000)).is_err());
        assert!(require_recording_format(wrong(1, 48_000)).is_err());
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
