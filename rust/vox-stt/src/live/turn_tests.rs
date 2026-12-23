use tokio::sync::mpsc;

use super::*;
use crate::{
    live::{
        silence::SpeechGaps,
        test_support::{assert_final, audio_window, gated_recording_of_decodes, recognized_length},
    },
    parakeet::Recognition,
    scheduler::{Scheduler, Work},
    Limits, TranscriptSegment, SAMPLE_RATE,
};
use std::time::Duration;
use tokio::time::timeout;

#[tokio::test]
async fn rollover_publishes_a_completion_when_silence_produces_no_new_speech() {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|_: &[f32]| {
            Ok(Recognition {
                text: "hello".into(),
                tokens: vec!["hello".into()],
                offsets: vec![0],
                durations: Vec::new(),
            })
        })
    })
    .unwrap();
    let (output, mut events) = mpsc::channel(4);
    let mut turn = LiveTurn::default();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    turn.rollover(audio_window(16_000), &mut decoder, &output)
        .await
        .unwrap();
    assert!(events.try_recv().is_err());
    turn.finish(&mut decoder, &output).await.unwrap();
    assert_eq!(
        events.recv().await,
        Some(LiveEvent::Transcript(TranscriptSegment {
            text: "hello".into(),
            start_sample: 200,
            end_sample: 16_200,
            words: Vec::new(),
        }))
    );
    assert_eq!(
        events.recv().await,
        Some(LiveEvent::UtteranceCompleted { end_sample: 16_200 })
    );
}

#[tokio::test]
async fn streaming_final_uses_worker_alignment_without_an_extra_decode() {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|_: &[f32]| {
            Ok(Recognition {
                text: "nice work".into(),
                tokens: vec!["nice".into(), " work".into()],
                offsets: vec![640, 3200],
                durations: vec![1600, 2400],
            })
        })
    })
    .unwrap();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let mut turn = LiveTurn {
        word_timestamps: true,
        ..LiveTurn::default()
    };
    let (output, mut events) = mpsc::channel(4);
    turn.set_candidate(audio_window(8_000), &mut decoder);
    turn.finish(&mut decoder, &output).await.unwrap();
    let Some(LiveEvent::Transcript(segment)) = events.recv().await else {
        panic!("missing final");
    };
    assert_eq!(segment.text, "nice work");
    assert_eq!(
        segment
            .words
            .iter()
            .map(|word| (word.text.as_str(), word.start_sample, word.end_sample))
            .collect::<Vec<_>>(),
        [("nice", 840, 2440), ("work", 3400, 5800)]
    );
    assert!(matches!(
        events.try_recv(),
        Ok(LiveEvent::UtteranceCompleted { end_sample: 8200 })
    ));
    assert!(events.try_recv().is_err());
}

#[tokio::test]
async fn early_decode_is_not_published_until_pause_ends() {
    let scheduler = Scheduler::start(Limits::default(), || Ok(recognized_length)).unwrap();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let mut turn = LiveTurn::default();
    let (output, mut events) = mpsc::channel(4);

    turn.set_candidate(audio_window(8_000), &mut decoder);
    turn.start_candidate(&mut decoder);
    let Some(Decoded::Final(window)) = decoder.completed().await.unwrap() else {
        panic!("expected final decode");
    };
    turn.accept_decode(window);
    assert!(events.try_recv().is_err());

    turn.finish(&mut decoder, &output).await.unwrap();
    assert_final(&mut events, 8_000);
}

#[tokio::test]
async fn automatic_release_does_not_dispatch_an_unrecognized_window() {
    let (scheduler, _gate, mut windows) = gated_recording_of_decodes();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let mut turn = LiveTurn::default();
    let (output, mut events) = mpsc::channel(4);
    turn.set_candidate(audio_window(8_000), &mut decoder);
    let outcome = timeout(
        Duration::from_secs(2),
        turn.commit_ready(&mut decoder, &output),
    )
    .await
    .expect("automatic release must not wait for recognition");
    assert!(matches!(outcome, Err(Error::Model(_))));
    assert!(windows.try_recv().is_err());
    assert!(events.try_recv().is_err());
}

#[tokio::test]
async fn a_long_pause_retains_its_words_without_committing_until_later_speech() {
    let scheduler = Scheduler::start(Limits::default(), || Ok(recognized_length)).unwrap();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let mut turn = LiveTurn::default();
    let (output, mut events) = mpsc::channel(4);
    turn.accept_decode(RecognizedWindow {
        start_sample: 0,
        end_sample: 8_000,
        pause: Some(PauseId(1)),
        speech_onset: None,
        recognition: recognized_length(&[0.0; 8_000]).unwrap(),
    });
    turn.retain_paused(&mut decoder, &output).await.unwrap();
    assert!(events.try_recv().is_err());
    turn.resume(&mut decoder);
    turn.accept_decode(RecognizedWindow {
        start_sample: 320_000,
        end_sample: 328_000,
        pause: Some(PauseId(2)),
        speech_onset: None,
        recognition: recognized_length(&[0.0; 8_000]).unwrap(),
    });
    turn.commit_ready(&mut decoder, &output).await.unwrap();
    for (start_sample, end_sample) in [(0, 8_000), (320_000, 328_000)] {
        assert_eq!(
            events.recv().await,
            Some(LiveEvent::Transcript(TranscriptSegment {
                text: "8000".into(),
                start_sample,
                end_sample,
                words: Vec::new(),
            }))
        );
    }
    assert_eq!(
        events.recv().await,
        Some(LiveEvent::UtteranceCompleted {
            end_sample: 328_000
        })
    );
}

#[tokio::test]
async fn a_ready_commit_never_invents_a_preview() {
    let scheduler = Scheduler::start(Limits::default(), || Ok(recognized_length)).unwrap();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    for already_offered in [false, true] {
        let mut turn = LiveTurn::default();
        let (output, mut events) = mpsc::channel(4);
        let window = RecognizedWindow {
            start_sample: 200,
            end_sample: 8_200,
            pause: Some(PauseId(1)),
            speech_onset: None,
            recognition: recognized_length(&[0.0; 8_000]).unwrap(),
        };
        if already_offered {
            turn.offer_preview(window.preview().unwrap(), &output);
        }
        turn.accept_decode(window);
        turn.commit_ready(&mut decoder, &output).await.unwrap();
        if already_offered {
            assert!(matches!(
                events.recv().await,
                Some(LiveEvent::TurnPreview { id: 1, .. })
            ));
        }
        assert_final(&mut events, 8_000);
    }
}

#[tokio::test]
async fn final_decode_shortens_a_gap_but_publishes_the_original_turn_span() {
    let rate = u64::from(SAMPLE_RATE);
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|audio: &[f32]| {
            Ok(Recognition {
                text: audio.len().to_string(),
                tokens: vec![audio.len().to_string()],
                offsets: vec![SAMPLE_RATE],
                durations: vec![SAMPLE_RATE / 2],
            })
        })
    })
    .unwrap();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let mut turn = LiveTurn {
        word_timestamps: true,
        ..LiveTurn::default()
    };
    let (output, mut events) = mpsc::channel(4);
    let audio = std::iter::repeat_n(0.0, (5 * rate) as usize).collect();
    let mut gaps = SpeechGaps::default();
    gaps.observe(0..rate, 0);
    gaps.observe(4 * rate..5 * rate, 0);
    let mut window = audio_window(0);
    window.end_sample = window.start_sample + 5 * rate;
    window.audio = gaps.prepare(&audio, 0, 0..5 * rate);

    turn.set_candidate(window, &mut decoder);
    turn.start_candidate(&mut decoder);
    let Some(Decoded::Final(recognized)) = decoder.completed().await.unwrap() else {
        panic!("expected final decode");
    };
    assert_eq!(recognized.recognition.text, "41600");
    assert_eq!(recognized.recognition.offsets, [SAMPLE_RATE]);
    turn.accept_decode(recognized);
    assert!(events.try_recv().is_err());
    turn.finish(&mut decoder, &output).await.unwrap();
    let LiveEvent::Transcript(segment) = events.try_recv().unwrap() else {
        panic!("expected final transcript")
    };
    assert_eq!(segment.start_sample, 200);
    assert_eq!(segment.end_sample, 200 + 5 * rate);
    assert_eq!(
        segment.words,
        [crate::TranscriptWord {
            text: "41600".into(),
            start_sample: 200 + rate,
            end_sample: 200 + 39 * rate / 10,
        }]
    );
    assert_eq!(
        events.try_recv().unwrap(),
        LiveEvent::UtteranceCompleted {
            end_sample: 200 + 5 * rate
        }
    );
}
