//! Speech audio kept as context for later synthesis: a live utterance's audio
//! in memory, and a recording's audio in a temporary WAV file of at most five
//! minutes.

use std::{io::BufWriter, path::Path};

use vox_runtime::pcm::f32_to_i16;

use crate::{Error, Result, SAMPLE_RATE};

const MAX_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
const MAX_RECORDING_SAMPLES: u64 = 300 * SAMPLE_RATE as u64;

/// A recording's decoded audio, kept as a temporary 16 kHz mono PCM16 WAV
/// file that is deleted when this is dropped.
#[derive(Debug)]
pub struct RecordingContextAudio {
    file: tempfile::TempPath,
    samples: u64,
}

impl RecordingContextAudio {
    /// The WAV file's path.
    pub fn path(&self) -> &Path {
        &self.file
    }

    /// The samples the file holds.
    pub fn samples(&self) -> u64 {
        self.samples
    }
}

pub(super) struct RecordingCapture {
    writer: hound::WavWriter<BufWriter<std::fs::File>>,
    file: tempfile::TempPath,
    samples: u64,
}

impl RecordingCapture {
    pub(super) async fn start() -> Option<Self> {
        tokio::task::spawn_blocking(|| {
            let (file, path) = tempfile::Builder::new()
                .suffix(".wav")
                .tempfile()
                .ok()?
                .into_parts();
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: SAMPLE_RATE,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let writer = hound::WavWriter::new(BufWriter::new(file), spec).ok()?;
            Some(Self {
                writer,
                file: path,
                samples: 0,
            })
        })
        .await
        .ok()
        .flatten()
    }

    pub(super) async fn append(
        mut self,
        start: u64,
        samples: Vec<f32>,
    ) -> Result<(Option<Self>, Vec<f32>)> {
        tokio::task::spawn_blocking(move || {
            let end = start.saturating_add(samples.len() as u64);
            let capture = if start <= self.samples && end <= MAX_RECORDING_SAMPLES {
                let overlap = self.samples.saturating_sub(start) as usize;
                let result = samples
                    .iter()
                    .skip(overlap)
                    .try_for_each(|sample| self.writer.write_sample(f32_to_i16(*sample)));
                if result.is_ok() {
                    self.samples = self.samples.max(end);
                    Some(self)
                } else {
                    None
                }
            } else {
                None
            };
            (capture, samples)
        })
        .await
        .map_err(|error| Error::Resource(std::io::Error::other(error)))
    }

    pub(super) async fn finish(self) -> Option<RecordingContextAudio> {
        tokio::task::spawn_blocking(move || {
            let Self {
                writer,
                file,
                samples,
            } = self;
            writer.finalize().ok()?;
            (samples > 0).then_some(RecordingContextAudio { file, samples })
        })
        .await
        .ok()
        .flatten()
    }
}

/// An utterance's audio, at most 30 seconds of 16 kHz mono PCM16.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextAudio {
    /// The session sample the audio starts at.
    pub start_sample: u64,
    /// The audio's samples.
    pub pcm: Vec<i16>,
}

#[derive(Default)]
pub(super) struct Capture {
    audio: Option<ContextAudio>,
    truncated: bool,
}

impl Capture {
    pub(super) fn append(&mut self, start_sample: u64, samples: impl Iterator<Item = f32>) {
        if self.truncated {
            return;
        }
        let audio = self.audio.get_or_insert_with(|| ContextAudio {
            start_sample,
            pcm: Vec::new(),
        });
        let end = audio.start_sample + audio.pcm.len() as u64;
        let missing = start_sample.saturating_sub(end);
        if missing > (MAX_SAMPLES - audio.pcm.len()) as u64 {
            self.truncate();
            return;
        }
        audio.pcm.resize(audio.pcm.len() + missing as usize, 0);
        let overlap = end.saturating_sub(start_sample) as usize;
        let remaining = MAX_SAMPLES - audio.pcm.len();
        let mut fresh = samples.skip(overlap).peekable();
        audio
            .pcm
            .extend(fresh.by_ref().take(remaining).map(f32_to_i16));
        if fresh.peek().is_some() {
            self.truncate();
        }
    }

    fn truncate(&mut self) {
        self.truncated = true;
        self.audio = None;
    }

    pub(super) fn finish(&mut self) -> Option<ContextAudio> {
        std::mem::take(self)
            .audio
            .filter(|audio| !audio.pcm.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn recording_spool_writes_only_fresh_samples_and_removes_file_on_drop() {
        let capture = RecordingCapture::start().await.unwrap();
        let (capture, first) = capture.append(0, vec![0.25, 0.5]).await.unwrap();
        assert_eq!(first, [0.25, 0.5]);
        let (capture, _) = capture.unwrap().append(1, vec![0.5, 0.75]).await.unwrap();
        let audio = capture.unwrap().finish().await.unwrap();
        assert_eq!(audio.samples(), 3);
        let path = audio.path().to_owned();
        let mut reader = hound::WavReader::open(&path).unwrap();
        assert_eq!(reader.spec().sample_rate, SAMPLE_RATE);
        let samples: Vec<_> = reader
            .samples::<i16>()
            .collect::<hound::Result<_>>()
            .unwrap();
        assert_eq!(samples, [8191, 16383, 24575]);
        drop(reader);
        drop(audio);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn over_limit_recording_removes_spool_and_keeps_decode_samples() {
        let mut capture = RecordingCapture::start().await.unwrap();
        let path = capture.file.to_path_buf();
        capture.samples = MAX_RECORDING_SAMPLES;
        let (capture, samples) = capture
            .append(MAX_RECORDING_SAMPLES, vec![0.5])
            .await
            .unwrap();
        assert!(capture.is_none());
        assert_eq!(samples, [0.5]);
        assert!(!path.exists());
    }

    #[test]
    fn capture_preserves_timeline_positions_when_vad_windows_have_gaps() {
        let mut capture = Capture::default();
        capture.append(100, [0.25, 0.25, 0.25].into_iter());
        capture.append(102, [0.25, 0.5].into_iter());
        capture.append(106, [0.75].into_iter());
        let audio = capture.finish().unwrap();
        assert_eq!(audio.start_sample, 100);
        assert_eq!(audio.pcm, [8191, 8191, 8191, 16383, 0, 0, 24575]);
        assert_eq!(capture.finish(), None);
    }

    #[test]
    fn oversized_turn_does_not_return_a_misleading_partial_capture() {
        let mut capture = Capture::default();
        capture.append(100, std::iter::repeat_n(0.1, MAX_SAMPLES + 1));
        capture.append(MAX_SAMPLES as u64 + 101, [0.1].into_iter());
        assert_eq!(capture.finish(), None);
        capture.append(100, [0.1].into_iter());
        assert!(capture.finish().is_some());
    }
}
