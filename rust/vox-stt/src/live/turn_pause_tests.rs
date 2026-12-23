use std::time::Duration;

use tokio::{sync::mpsc, time::timeout};

use super::*;
use crate::{
    live::{
        decoded::Decoded,
        test_support::{assert_final, audio_window, gated_recording_of_decodes, recognized_length},
    },
    scheduler::{Scheduler, Work},
    Error, Limits, TranscriptSegment,
};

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
