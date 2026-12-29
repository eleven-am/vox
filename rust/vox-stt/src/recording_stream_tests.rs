use super::*;
use crate::{
    parakeet::Recognition,
    scheduler::{Scheduler, Work},
    Limits, RecordingOptions,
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
                    durations: vec![1],
                })
            })
        },
    )
    .unwrap();
    let mut stream = RecordingStream::new(
        RecordingJob::for_test(
            scheduler.admit(Work::Recording).unwrap(),
            256_000,
            RecordingOptions {
                word_timestamps: true,
                capture_context: true,
                ..Default::default()
            },
        ),
        RecordingStreamFormat::Pcm16(SAMPLE_RATE),
        1_000,
        250,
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
        RecordingJob::for_test(
            scheduler.admit(Work::Recording).unwrap(),
            1_000_000,
            RecordingOptions::default(),
        ),
        RecordingStreamFormat::Pcm16(SAMPLE_RATE),
        29_100,
        1_000,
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
            RecordingJob::for_test(
                scheduler.admit(Work::Recording).unwrap(),
                2_000_000,
                RecordingOptions::default(),
            ),
            RecordingStreamFormat::Pcm16(SAMPLE_RATE),
            1_000,
            800,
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
    assert_eq!(
        together.0, [SAMPLE_RATE as usize; 6],
        "full windows at six stream checkpoints"
    );
    assert!(!together.1.is_empty());
}
