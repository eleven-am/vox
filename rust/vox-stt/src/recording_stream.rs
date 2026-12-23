use std::time::{Duration, Instant};

use tokio::time::timeout;

use crate::{
    pcm::PcmNormalizer,
    recording::{decode_audio_chunk, normalize_encoded, RecordingWindows},
    scheduler::Admission,
    stitch::OVERLAP_SAMPLES,
    Error, RecordingFormat, RecordingOptions, RecordingSummary, Result, TranscriptSegment,
    MAX_WINDOW_SAMPLES, SAMPLE_RATE,
};

const MAX_FRAME_SAMPLES: usize = 120 * SAMPLE_RATE as usize;
pub const MAX_RECORDING_STREAM_FRAME_BYTES: usize = 8 * 1024 * 1024;
const CHUNK_WORK_LIMIT: Duration = Duration::from_secs(60);

#[derive(Clone, Copy)]
pub enum RecordingStreamFormat {
    Pcm16(u32),
    Encoded(RecordingFormat),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        parakeet::Recognition,
        scheduler::{Scheduler, Work},
        Limits,
    };

    #[tokio::test]
    async fn recording_reports_progress_before_end_and_releases_admission() {
        let scheduler = Scheduler::start(
            Limits {
                recordings: 1,
                ..Default::default()
            },
            || {
                Ok(|audio: &[f32]| {
                    assert!(audio.len() <= MAX_WINDOW_SAMPLES);
                    Ok(Recognition {
                        text: "one".into(),
                        tokens: vec!["one".into()],
                        offsets: vec![0],
                        durations: vec![],
                    })
                })
            },
        )
        .unwrap();
        let mut stream = RecordingStream::new(
            scheduler.admit(Work::Recording).unwrap(),
            256_000,
            RecordingStreamFormat::Pcm16(SAMPLE_RATE),
            1_000,
            250,
            RecordingOptions {
                word_timestamps: true,
                capture_context: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(matches!(scheduler.admit(Work::Recording), Err(Error::Busy)));
        let frame = vec![0; SAMPLE_RATE as usize];
        let mut segments = Vec::new();
        for count in 0..4 {
            let progress = stream
                .submit(&frame, |segment| {
                    segments.push(segment);
                    Ok(())
                })
                .await
                .unwrap();
            if count == 0 {
                assert!(progress.is_none());
            }
            if count == 1 {
                assert_eq!(
                    progress,
                    Some(RecordingProgress {
                        uploaded_samples: u64::from(SAMPLE_RATE),
                        processed_samples: u64::from(SAMPLE_RATE) * 3 / 4,
                        chunks_completed: 1,
                    })
                );
            }
        }
        let (summary, _) = stream
            .finish(|segment| {
                segments.push(segment);
                Ok(())
            })
            .await
            .unwrap();
        assert_eq!(summary.duration_samples, u64::from(SAMPLE_RATE) * 2);
        let context = summary.context_audio.unwrap();
        let wave = hound::WavReader::open(context.path()).unwrap();
        assert_eq!(u64::from(wave.duration()), summary.duration_samples);
        assert!(!segments.is_empty());
        assert!(segments.iter().all(|segment| !segment.words.is_empty()));
        assert!(scheduler.admit(Work::Recording).is_ok());
    }

    #[tokio::test]
    async fn a_checkpoint_just_after_internal_decode_emits_progress_before_end() {
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|_: &[f32]| {
                Ok(Recognition {
                    text: String::new(),
                    tokens: vec![],
                    offsets: vec![],
                    durations: vec![],
                })
            })
        })
        .unwrap();
        let mut stream = RecordingStream::new(
            scheduler.admit(Work::Recording).unwrap(),
            1_000_000,
            RecordingStreamFormat::Pcm16(SAMPLE_RATE),
            29_100,
            1_000,
            RecordingOptions::default(),
        )
        .unwrap();
        let samples = 29_100 * SAMPLE_RATE as usize / 1000;
        let progress = stream
            .submit(&vec![0; samples * 2], |_| Ok(()))
            .await
            .unwrap();
        assert_eq!(
            progress,
            Some(RecordingProgress {
                uploaded_samples: samples as u64,
                processed_samples: samples as u64 - u64::from(SAMPLE_RATE),
                chunks_completed: 1,
            })
        );
    }

    #[tokio::test]
    async fn recording_decode_boundaries_do_not_depend_on_websocket_frame_boundaries() {
        async fn record(frame_ms: &[usize]) -> (Vec<usize>, Vec<TranscriptSegment>) {
            let (attempts, mut decoded) = tokio::sync::mpsc::unbounded_channel();
            let scheduler = Scheduler::start(Limits::default(), move || {
                Ok(move |audio: &[f32]| {
                    attempts.send(audio.len()).unwrap();
                    let text = audio.len().to_string();
                    Ok(Recognition {
                        text: text.clone(),
                        tokens: vec![text],
                        offsets: vec![0],
                        durations: vec![],
                    })
                })
            })
            .unwrap();
            let mut stream = RecordingStream::new(
                scheduler.admit(Work::Recording).unwrap(),
                2_000_000,
                RecordingStreamFormat::Pcm16(SAMPLE_RATE),
                1_000,
                800,
                RecordingOptions::default(),
            )
            .unwrap();
            let mut segments = Vec::new();
            let mut last_progress = None;
            for frame in frame_ms {
                let samples = vec![0; *frame * SAMPLE_RATE as usize * 2 / 1000];
                let progress = stream
                    .submit(&samples, |segment| {
                        segments.push(segment);
                        Ok(())
                    })
                    .await
                    .unwrap();
                if let Some(progress) = progress {
                    last_progress = Some(progress);
                }
            }
            let rate = u64::from(SAMPLE_RATE);
            assert_eq!(
                last_progress,
                Some(RecordingProgress {
                    uploaded_samples: 2 * rate,
                    processed_samples: rate * 6 / 5,
                    chunks_completed: 6,
                })
            );
            let (summary, _) = stream
                .finish(|segment| {
                    segments.push(segment);
                    Ok(())
                })
                .await
                .unwrap();
            assert_eq!(summary.duration_samples, 2 * u64::from(SAMPLE_RATE));
            let mut attempts = Vec::new();
            while let Ok(samples) = decoded.try_recv() {
                attempts.push(samples);
            }
            (attempts, segments)
        }

        let together = record(&[2_000]).await;
        let staggered = record(&[1_100, 370, 530]).await;
        assert_eq!(together, staggered);
        assert_eq!(together.0, [16_000, 11_200, 11_200, 11_200, 11_200, 11_200]);
        assert!(!together.1.is_empty());
    }
}

enum Input {
    Pcm16 {
        rate: u32,
        normalizer: PcmNormalizer,
    },
    Encoded(RecordingFormat),
}

#[derive(Debug, PartialEq, Eq)]
pub struct RecordingProgress {
    pub uploaded_samples: u64,
    pub processed_samples: u64,
    pub chunks_completed: u64,
}

pub struct RecordingStream {
    input: Input,
    windows: RecordingWindows,
    bytes_left: u64,
    uploaded: u64,
    next_boundary: u64,
    stride: u64,
    overlap: u64,
    completed: u64,
    processing: Duration,
}

impl RecordingStream {
    pub(crate) fn new(
        admission: Admission,
        byte_limit: u64,
        format: RecordingStreamFormat,
        chunk_ms: u32,
        overlap_ms: u32,
        options: RecordingOptions,
    ) -> Result<Self> {
        if !(1000..=120_000).contains(&chunk_ms) || overlap_ms > 10_000 || overlap_ms >= chunk_ms {
            return Err(Error::InvalidAudio(
                "invalid recording stream chunk or overlap",
            ));
        }
        let input = match format {
            RecordingStreamFormat::Pcm16(rate) if (8_000..=192_000).contains(&rate) => {
                Input::Pcm16 {
                    rate,
                    normalizer: PcmNormalizer::new(rate, 1)?,
                }
            }
            RecordingStreamFormat::Pcm16(_) => {
                return Err(Error::InvalidAudio("expected mono PCM at 8–192 kHz"));
            }
            RecordingStreamFormat::Encoded(format) => Input::Encoded(format),
        };
        let chunk = chunk_ms as usize * SAMPLE_RATE as usize / 1000;
        let overlap = overlap_ms as usize * SAMPLE_RATE as usize / 1000;
        let window = chunk.min(MAX_WINDOW_SAMPLES);
        let window_overlap = overlap.min(OVERLAP_SAMPLES).min(window / 2);
        Ok(Self {
            input,
            windows: RecordingWindows::new(admission, options, window, window_overlap),
            bytes_left: byte_limit,
            uploaded: 0,
            next_boundary: chunk as u64,
            stride: (chunk - overlap) as u64,
            overlap: overlap as u64,
            completed: 0,
            processing: Duration::ZERO,
        })
    }

    pub async fn submit(
        &mut self,
        data: &[u8],
        emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<Option<RecordingProgress>> {
        if data.len() > MAX_RECORDING_STREAM_FRAME_BYTES {
            return Err(Error::InvalidAudio(
                "recording audio frame exceeds its byte limit",
            ));
        }
        self.bytes_left =
            self.bytes_left
                .checked_sub(data.len() as u64)
                .ok_or(Error::InvalidAudio(
                    "recording exceeds the configured byte limit",
                ))?;
        if data.is_empty() {
            return Ok(None);
        }
        let mut closed = self.windows.closed();
        tokio::select! {
            _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
            result = timeout(CHUNK_WORK_LIMIT, self.decode_and_process(data, emit)) =>
                result.map_err(|_| Error::InvalidAudio("recording frame processing timed out"))?,
        }
    }

    async fn decode_and_process(
        &mut self,
        data: &[u8],
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<Option<RecordingProgress>> {
        let samples = match &mut self.input {
            Input::Pcm16 { rate, normalizer } => {
                if data.len() % 2 != 0 {
                    return Err(Error::InvalidAudio(
                        "expected complete PCM16 samples in each frame",
                    ));
                }
                if data.len() / 2 > MAX_FRAME_SAMPLES / SAMPLE_RATE as usize * *rate as usize {
                    return Err(Error::InvalidAudio("PCM frame exceeds its duration limit"));
                }
                let pcm: Vec<_> = data
                    .chunks_exact(2)
                    .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                    .collect();
                normalizer.normalize(&pcm, false)
            }
            Input::Encoded(format) => {
                let mut samples = decode_audio_chunk(
                    data,
                    self.windows.hold_slot(),
                    Some(*format),
                    MAX_FRAME_SAMPLES,
                )
                .await?;
                normalize_encoded(&mut samples);
                samples
            }
        };
        self.push_samples(&samples, &mut emit).await
    }

    async fn push_samples(
        &mut self,
        mut samples: &[f32],
        emit: &mut impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<Option<RecordingProgress>> {
        let started = Instant::now();
        let previous_completed = self.completed;
        while !samples.is_empty() {
            let remaining = (self.next_boundary - self.uploaded) as usize;
            let count = samples.len().min(remaining);
            self.windows.push(&samples[..count], &mut *emit).await?;
            self.uploaded += count as u64;
            samples = &samples[count..];
            if self.uploaded < self.next_boundary {
                continue;
            }
            if self.windows.decoded_samples() < self.next_boundary {
                self.windows.commit_pending(&mut *emit).await?;
            }
            self.completed += 1;
            self.next_boundary += self.stride;
        }
        self.processing += started.elapsed();
        if self.completed == previous_completed {
            return Ok(None);
        }
        Ok(Some(RecordingProgress {
            uploaded_samples: self.uploaded,
            processed_samples: self.next_boundary - self.stride - self.overlap,
            chunks_completed: self.completed,
        }))
    }

    pub async fn finish(
        mut self,
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<(RecordingSummary, Duration)> {
        let mut closed = self.windows.closed();
        let result = async {
            if let Input::Pcm16 { normalizer, .. } = &mut self.input {
                let tail = normalizer.normalize(&[], true);
                self.push_samples(&tail, &mut emit).await?;
            }
            let started = Instant::now();
            let summary = self.windows.finish(emit).await?;
            Ok((summary, self.processing + started.elapsed()))
        };
        tokio::select! {
            _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
            result = timeout(CHUNK_WORK_LIMIT, result) =>
                result.map_err(|_| Error::InvalidAudio("recording finalization timed out"))?,
        }
    }
}
