//! EOF-anchored recognition and stitching through the recording file path.

use std::{
    ops::Range,
    sync::{Arc, Mutex},
};

use super::*;

const SECOND: u64 = SAMPLE_RATE as u64;
const WINDOW: u64 = 15 * SECOND;
const STRIDE: u64 = 14 * SECOND;
const WAVE_STEP: u64 = SECOND / 200;
const WORD_START: u64 = SECOND / 8;
const WORD_LENGTH: u64 = SECOND / 8;
const PCM_SCALE: f32 = 32768.0;

fn pcm_sample(position: u64) -> i16 {
    (position / WAVE_STEP) as i16
}

fn ramp_wav(duration: u64) -> File {
    let file = tempfile::tempfile().unwrap();
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(std::io::BufWriter::new(&file), spec).unwrap();
    for position in 0..duration {
        writer.write_sample(pcm_sample(position)).unwrap();
    }
    writer.finalize().unwrap();
    file
}

fn recognize(
    samples: &[f32],
    speech: &[u64],
    windows: &Mutex<Vec<Range<u64>>>,
) -> crate::Result<Recognition> {
    let start = (samples[0] * PCM_SCALE).round() as u64 * WAVE_STEP;
    let end = start + samples.len() as u64;
    assert!(
        end - start <= WINDOW,
        "window {start}..{end} got {} samples, want at most {WINDOW}",
        samples.len()
    );
    for (offset, sample) in samples.iter().enumerate() {
        let position = start + offset as u64;
        assert_eq!(
            *sample,
            f32::from(pcm_sample(position)) / PCM_SCALE,
            "window sample at {position}"
        );
    }
    windows.lock().unwrap().push(start..end);
    let mut recognition = Recognition {
        text: String::new(),
        tokens: Vec::new(),
        offsets: Vec::new(),
        durations: Vec::new(),
    };
    if end - start == WINDOW {
        for &position in speech {
            if position < start || position + WORD_LENGTH > end {
                continue;
            }
            let word = format!("word{}", position / SECOND);
            let token = if recognition.text.is_empty() {
                word
            } else {
                format!(" {word}")
            };
            recognition.text.push_str(&token);
            recognition.tokens.push(token);
            recognition.offsets.push((position - start) as u32);
            recognition.durations.push(WORD_LENGTH as u32);
        }
    }
    Ok(recognition)
}

async fn assert_tail(duration: u64, speech: Vec<u64>, expected_windows: Vec<Range<u64>>) {
    let expected_words: Vec<_> = speech
        .iter()
        .map(|&position| {
            (
                format!("word{}", position / SECOND),
                position,
                position + WORD_LENGTH,
            )
        })
        .collect();
    let recognizer_windows = Arc::new(Mutex::new(Vec::new()));
    let recorded_windows = Arc::clone(&recognizer_windows);
    let scheduler = Scheduler::start(Limits::default(), move || {
        Ok(move |samples: &[f32]| recognize(samples, &speech, &recorded_windows))
    })
    .unwrap();
    let mut segments = Vec::new();
    let summary = transcribe(
        RecordingJob::for_test(
            scheduler.admit(Work::Recording).unwrap(),
            10_000_000,
            RecordingOptions {
                capture_context: true,
                word_timestamps: true,
                ..Default::default()
            },
        ),
        ramp_wav(duration),
        |segment| {
            segments.push(segment);
            Ok(())
        },
    )
    .await
    .unwrap();

    assert_transcript(duration, &segments, expected_words);
    assert_eq!(
        *recognizer_windows.lock().unwrap(),
        expected_windows,
        "decoded windows for {duration} samples"
    );
    assert_recording(duration, summary);
}

fn assert_transcript(
    duration: u64,
    segments: &[TranscriptSegment],
    expected_words: Vec<(String, u64, u64)>,
) {
    let words: Vec<_> = segments
        .iter()
        .flat_map(|segment| &segment.words)
        .map(|word| (word.text.clone(), word.start_sample, word.end_sample))
        .collect();
    assert_eq!(
        words, expected_words,
        "word coverage and timestamps for {duration} samples"
    );
    let text = segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let expected_text = expected_words
        .iter()
        .map(|(word, _, _)| word.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(text, expected_text, "transcript for {duration} samples");
}

fn assert_recording(duration: u64, summary: RecordingSummary) {
    assert_eq!(
        summary.duration_samples, duration,
        "recording summary for {duration} samples"
    );
    let captured = summary.context_audio.unwrap();
    assert_eq!(
        captured.samples(),
        duration,
        "context samples for {duration} samples"
    );
    let mut reader = hound::WavReader::open(captured.path()).unwrap();
    assert_eq!(
        u64::from(reader.duration()),
        duration,
        "captured WAV length for {duration} samples"
    );
    for (index, sample) in reader.samples::<i16>().enumerate() {
        let got = sample.expect("captured sample");
        let want = pcm_sample(index as u64);
        assert!(
            got.abs_diff(want) <= 1,
            "captured sample {index} got {got}, want {want} ±1"
        );
    }
}

fn full_windows(duration: u64) -> Vec<Range<u64>> {
    (0..=duration - WINDOW)
        .step_by(STRIDE as usize)
        .map(|start| start..start + WINDOW)
        .collect()
}

fn words_through(duration: u64) -> Vec<u64> {
    (WORD_START..=duration - WORD_LENGTH)
        .step_by(SECOND as usize)
        .collect()
}

#[tokio::test]
async fn files_from_17_to_24_seconds_keep_tail_words_and_absolute_times() {
    for seconds in 17..=24 {
        let duration = seconds * SECOND;
        assert_tail(
            duration,
            words_through(duration),
            vec![0..WINDOW, duration - WINDOW..duration],
        )
        .await;
    }
}

#[tokio::test]
async fn files_just_past_a_boundary_reuse_real_audio_for_the_last_window() {
    for boundary in [15, 29, 43, 57] {
        let duration = boundary * SECOND + 2 * WAVE_STEP;
        let mut windows = full_windows(duration);
        windows.push(duration - WINDOW..duration);
        assert_tail(duration, words_through(duration), windows).await;
    }
}

#[tokio::test]
async fn files_ending_at_a_full_window_are_not_decoded_twice() {
    for seconds in [15, 29, 43, 57] {
        let duration = seconds * SECOND;
        assert_tail(duration, words_through(duration), full_windows(duration)).await;
    }
}

#[tokio::test]
async fn a_147_54_second_file_keeps_every_word_in_its_original_position() {
    let duration = 147 * SECOND + 54 * SECOND / 100;
    let mut windows = full_windows(duration);
    windows.push(duration - WINDOW..duration);
    assert_tail(duration, words_through(duration), windows).await;
}

#[tokio::test]
async fn a_large_overlap_without_shared_words_keeps_words_on_both_sides_of_the_midpoint() {
    let duration = 18 * SECOND;
    assert_tail(
        duration,
        vec![SECOND + WORD_START, 17 * SECOND + WORD_START],
        vec![0..WINDOW, 3 * SECOND..duration],
    )
    .await;
}
