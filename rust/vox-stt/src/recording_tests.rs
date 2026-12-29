use std::{
    io::{Read, Seek, Write},
    process::Command,
};

use crate::{
    parakeet::Recognition,
    scheduler::{Scheduler, Work},
    Error, Limits, SAMPLE_RATE,
};

use super::*;

fn wav(seconds: u32) -> File {
    let length = seconds * SAMPLE_RATE * 2;
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(length + 36).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&[16, 0, 0, 0, 1, 0, 1, 0]).unwrap();
    file.write_all(&SAMPLE_RATE.to_le_bytes()).unwrap();
    file.write_all(&(SAMPLE_RATE * 2).to_le_bytes()).unwrap();
    file.write_all(&[2, 0, 16, 0]).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&length.to_le_bytes()).unwrap();
    file.set_len(u64::from(length) + 44).unwrap();
    file
}

fn streaming_wav(seconds: u32, trailing: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut source = wav(seconds);
    source.rewind().unwrap();
    source.read_to_end(&mut bytes).unwrap();
    bytes[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    bytes[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
    bytes.extend_from_slice(trailing);
    bytes
}

#[tokio::test]
async fn a_streaming_wav_message_decodes_in_full() {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|_: &[f32]| panic!("a container decoder must not run Parakeet"))
    })
    .unwrap();
    let admission = scheduler.admit(Work::Recording).unwrap();
    let wav = RecordingFormat::from_hint("wav");
    for trailing in [&[][..], &[7][..]] {
        let samples = decode_audio_chunk(
            &streaming_wav(1, trailing),
            admission.hold_slot(),
            wav,
            SAMPLE_RATE as usize,
        )
        .await
        .unwrap();
        assert_eq!(samples.len(), SAMPLE_RATE as usize);
    }
}

#[tokio::test]
async fn a_streaming_wav_upload_is_transcribed_in_full() {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|_: &[f32]| {
            Ok(Recognition {
                text: "one".into(),
                tokens: vec!["one".into()],
                offsets: vec![0],
                durations: Vec::new(),
            })
        })
    })
    .unwrap();
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&streaming_wav(2, &[])).unwrap();
    let admission = scheduler.admit(Work::Recording).unwrap();
    let summary = transcribe(
        RecordingJob::for_test(admission, 10_000_000, Default::default()),
        file,
        |_| Ok(()),
    )
    .await
    .unwrap();
    assert_eq!(summary.duration_samples, 2 * u64::from(SAMPLE_RATE));
}

#[tokio::test]
async fn encoded_messages_decode_independently_and_reject_excess_samples() {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|_: &[f32]| panic!("a container decoder must not run Parakeet"))
    })
    .unwrap();
    let admission = scheduler.admit(Work::Recording).unwrap();
    let mut fixture = wav(1);
    fixture.rewind().unwrap();
    let mut bytes = Vec::new();
    fixture.read_to_end(&mut bytes).unwrap();
    let wav = RecordingFormat::from_hint("wav").unwrap();
    for _ in 0..2 {
        let samples = decode_audio_chunk(
            &bytes,
            admission.hold_slot(),
            Some(wav),
            SAMPLE_RATE as usize,
        )
        .await
        .unwrap();
        assert_eq!(samples.len(), SAMPLE_RATE as usize);
    }
    let limit = decode_audio_chunk(
        &bytes,
        admission.hold_slot(),
        Some(wav),
        SAMPLE_RATE as usize - 1,
    )
    .await;
    assert!(matches!(limit, Err(Error::InvalidAudio(_))));
}

#[tokio::test]
async fn a_long_file_is_decoded_in_bounded_windows_and_reports_the_full_duration() {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|samples: &[f32]| {
            assert!(samples.len() <= MAX_WINDOW_SAMPLES);
            Ok(Recognition {
                text: "one".into(),
                tokens: vec!["one".into()],
                offsets: vec![0],
                durations: vec![1],
            })
        })
    })
    .unwrap();
    let mut texts = Vec::new();
    let admission = scheduler.admit(Work::Recording).unwrap();
    let options = RecordingOptions {
        capture_context: true,
        word_timestamps: true,
        ..Default::default()
    };
    let summary = transcribe(
        RecordingJob::for_test(admission, 10_000_000, options),
        wav(45),
        |segment| {
            texts.push(segment);
            Ok(())
        },
    )
    .await
    .unwrap();
    assert_eq!(summary.duration_samples, 45 * u64::from(SAMPLE_RATE));
    let captured = summary.context_audio.unwrap();
    assert_eq!(captured.samples(), summary.duration_samples);
    let wave = hound::WavReader::open(captured.path()).unwrap();
    assert_eq!(u64::from(wave.duration()), summary.duration_samples);
    assert_eq!(summary.segments, texts.len() as u64);
    assert!(!texts.is_empty());
    assert!(texts
        .iter()
        .all(|segment| segment.words.len() == 1 && segment.words[0].text == "one"));
    assert!(texts
        .windows(2)
        .all(|pair| pair[0].end_sample <= pair[1].start_sample));
    assert_eq!(scheduler.load().recordings, 0);
}

#[tokio::test]
async fn a_seekable_m4a_with_metadata_at_the_end_decodes_without_client_conversion() {
    let directory = tempfile::tempdir().unwrap();
    let destination = directory.path().join("recording.m4a");
    assert!(Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1",
            "-c:a",
            "aac"
        ])
        .arg(&destination)
        .status()
        .unwrap()
        .success());
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|samples: &[f32]| {
            assert!(samples.iter().any(|sample| sample.abs() > 0.01));
            Ok(Recognition {
                text: "decoded".into(),
                tokens: vec!["decoded".into()],
                offsets: vec![0],
                durations: Vec::new(),
            })
        })
    })
    .unwrap();
    let mut transcript = None;
    let admission = scheduler.admit(Work::Recording).unwrap();
    let summary = transcribe(
        RecordingJob::for_test(
            admission,
            10_000_000,
            RecordingOptions {
                capture_context: true,
                format: RecordingFormat::from_hint("m4a"),
                ..Default::default()
            },
        ),
        File::open(destination).unwrap(),
        |segment| {
            transcript = Some(segment);
            Ok(())
        },
    )
    .await
    .unwrap();
    assert!(summary.duration_samples >= u64::from(SAMPLE_RATE));
    let captured = summary.context_audio.unwrap();
    assert_eq!(captured.samples(), summary.duration_samples);
    let mut wave = hound::WavReader::open(captured.path()).unwrap();
    assert!(wave
        .samples::<i16>()
        .any(|sample| sample.unwrap().unsigned_abs() > 300));
    assert_eq!(transcript.unwrap().text, "decoded");
}

#[test]
fn decoder_hints_resolve_only_whitelisted_containers() {
    assert_eq!(
        RecordingFormat::from_hint("M4A"),
        Some(RecordingFormat("mov"))
    );
    assert_eq!(
        RecordingFormat::from_hint("x-wav"),
        Some(RecordingFormat("wav"))
    );
    assert_eq!(
        RecordingFormat::from_hint("webm"),
        Some(RecordingFormat("matroska"))
    );
    assert_eq!(RecordingFormat::from_hint("concat"), None);
    assert_eq!(RecordingFormat::from_hint("s16le"), None);
}

#[tokio::test]
async fn a_wrong_explicit_container_fails_before_recognition() {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|_: &[f32]| panic!("a malformed recording must not be sent to Parakeet"))
    })
    .unwrap();
    let admission = scheduler.admit(Work::Recording).unwrap();
    let result = transcribe(
        RecordingJob::for_test(
            admission,
            100_000,
            RecordingOptions {
                format: RecordingFormat::from_hint("flac"),
                ..Default::default()
            },
        ),
        wav(1),
        |_| panic!("a malformed recording must not emit a transcript"),
    )
    .await;
    assert!(matches!(
        result,
        Err(Error::RecordingDecode(_)) | Err(Error::InvalidAudio(_))
    ));
}

#[path = "recording_tail_tests.rs"]
mod tail;

#[path = "recording_silence_tests.rs"]
mod silence;
