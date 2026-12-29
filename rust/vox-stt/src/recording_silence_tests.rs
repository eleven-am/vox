//! Speech near EOF followed by a decoder guess in trailing silence.

use super::*;
use crate::{
    stitch::{Stitcher, Window},
    RecordingStream, RecordingStreamFormat,
};

const PCM_SCALE: f32 = 32768.0;
const SECOND: usize = SAMPLE_RATE as usize;
const WINDOW: usize = MAX_WINDOW_SAMPLES;
const BYTE_LIMIT: u64 = 2_000_000;
const REAL_WORD: usize = 2 * SECOND;
const GUESSED_WORD: usize = SECOND / 4;

fn speech() -> Vec<i16> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../bundle/chatterbox-default-voice.wav");
    let mut reader = hound::WavReader::open(path).expect("bundled speech");
    let samples: Vec<_> = reader
        .samples::<i16>()
        .collect::<std::result::Result<_, _>>()
        .expect("PCM16 data");
    let source_rate = reader.spec().sample_rate as usize;
    (0..samples.len() * SECOND / source_rate)
        .map(|index| samples[index * source_rate / SECOND])
        .collect()
}

fn tail_samples(duration: usize) -> Vec<i16> {
    let voice = speech();
    let mut samples = vec![0; duration];
    let end = duration - SECOND;
    samples[end - voice.len()..end].copy_from_slice(&voice);
    samples
}

fn wave(samples: &[i16]) -> File {
    let file = tempfile::tempfile().expect("recording file");
    let mut writer = hound::WavWriter::new(
        std::io::BufWriter::new(&file),
        hound::WavSpec {
            channels: 1,
            sample_rate: SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .expect("WAV header");
    for &sample in samples {
        writer.write_sample(sample).expect("recording sample");
    }
    writer.finalize().expect("WAV length");
    file
}

fn scripted_decode(duration: usize) -> Admission {
    let scheduler = Scheduler::start(Limits::default(), move || {
        let preceding = duration.saturating_sub(WINDOW).div_ceil(WINDOW - SECOND);
        let count = std::sync::atomic::AtomicUsize::new(0);
        Ok(move |audio: &[f32]| {
            if count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < preceding {
                return Ok(Recognition {
                    text: String::new(),
                    tokens: vec![],
                    offsets: vec![],
                    durations: vec![],
                });
            }
            assert_eq!(
                audio.len(),
                WINDOW.min(duration),
                "final window samples for {duration} samples"
            );
            Ok(Recognition {
                text: "away guess".into(),
                tokens: vec!["away".into(), " guess".into()],
                offsets: vec![
                    (audio.len() - REAL_WORD) as u32,
                    (audio.len() - GUESSED_WORD) as u32,
                ],
                durations: vec![REAL_WORD as u32, (GUESSED_WORD / 2) as u32],
            })
        })
    })
    .expect("start scripted recognition");
    scheduler.admit(Work::Recording).expect("admit recording")
}

#[tokio::test]
async fn short_exact_and_partial_windows_reject_a_positive_duration_guess_after_speech() {
    for duration in [
        10 * SECOND,
        WINDOW,
        WINDOW + 1,
        29 * SECOND,
        29 * SECOND + 1,
    ] {
        let mut text = Vec::new();
        let summary = transcribe(
            RecordingJob::for_test(
                scripted_decode(duration),
                BYTE_LIMIT,
                RecordingOptions::default(),
            ),
            wave(&tail_samples(duration)),
            |segment| {
                text.push(segment.text);
                Ok(())
            },
        )
        .await
        .expect("transcribe file");
        assert_eq!(text, ["away"], "kept words for {duration} samples");
        assert_eq!(
            summary.duration_samples, duration as u64,
            "file length for {duration} samples"
        );
    }
}

#[tokio::test]
async fn streamed_tail_uses_full_context_and_omits_a_positive_duration_guess() {
    let duration = 18 * SECOND;
    let input: Vec<u8> = tail_samples(duration)
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    let mut stream = RecordingStream::new(
        RecordingJob::for_test(
            scripted_decode(duration),
            BYTE_LIMIT,
            RecordingOptions {
                word_timestamps: true,
                ..Default::default()
            },
        ),
        RecordingStreamFormat::Pcm16(SAMPLE_RATE),
        30_000,
        1_000,
    )
    .expect("open recording");
    let mut text = Vec::new();
    stream
        .submit(&input, |segment| {
            text.push(segment);
            Ok(())
        })
        .await
        .expect("upload");
    let (summary, _) = stream
        .finish(|segment| {
            text.push(segment);
            Ok(())
        })
        .await
        .expect("finish");
    assert_eq!(
        summary.duration_samples, duration as u64,
        "stream length for {duration} samples"
    );
    assert_eq!(text.len(), 1, "kept segments for {duration} samples");
    assert_eq!(text[0].text, "away", "kept words for {duration} samples");
    assert_eq!(
        text[0].words[0].start_sample,
        (duration - REAL_WORD) as u64,
        "file-relative word start"
    );
}

async fn quiet_speech_end(duration: usize) -> usize {
    let original = tail_samples(duration);
    let mut samples: Vec<_> = original
        .iter()
        .map(|sample| f32::from(*sample) / PCM_SCALE)
        .collect();
    let ending = &mut samples[duration - 3 * SECOND..duration - SECOND];
    let rms = (ending.iter().map(|x| x * x).sum::<f32>() / ending.len() as f32).sqrt();
    let gain = 10_f32.powf(-50.0 / 20.0) / rms;
    for sample in ending {
        *sample *= gain;
    }
    let end = crate::recording::tail::speech_end(Arc::new(crate::live::test_silero()), samples, 0)
        .await
        .expect("run Silero");
    end.expect("detect the final pause") as usize
}

#[tokio::test]
async fn silero_detects_the_pause_after_quiet_speech() {
    let duration = 10 * SECOND;
    let end = quiet_speech_end(duration).await;
    assert!(
        (duration - REAL_WORD..duration - GUESSED_WORD).contains(&end),
        "for -50 dBFS speech at EOF got {end}, want a boundary between the real word and the guess"
    );
}

#[tokio::test]
async fn quiet_speech_preceding_a_zero_duration_guess_survives_the_tail_filter() {
    let duration = 10 * SECOND;
    let end = quiet_speech_end(duration).await;
    let decoded = Recognition {
        text: "quiet guess".into(),
        tokens: vec!["quiet".into(), " guess".into()],
        offsets: vec![
            (duration - REAL_WORD) as u32,
            (duration - GUESSED_WORD) as u32,
        ],
        durations: vec![SECOND as u32, 0],
    };
    let mut stitcher = Stitcher::recording(true);
    stitcher
        .push(Window::from_recognition(decoded, 0, duration as u64))
        .expect("accept quiet speech");
    let kept = stitcher
        .finish_recording(Some(end as u64), END_TOLERANCE)
        .expect("finish")
        .expect("quiet speech");
    assert_eq!(
        kept.text, "quiet",
        "last word at -50 dBFS followed by zero-duration guess"
    );
}
