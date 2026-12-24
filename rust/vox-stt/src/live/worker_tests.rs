use tokio::sync::mpsc;

use super::*;
use crate::{
    live::test_support::{audio_window, segmenter},
    scheduler::{Scheduler, Work},
    Limits,
};

fn rejecting_decoder() -> LiveDecoder {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|_: &[f32]| Err(Error::Rejected("Parakeet rejected this window".into())))
    })
    .unwrap();
    LiveDecoder::new(scheduler.admit(Work::Live).unwrap())
}

#[tokio::test]
async fn a_rejected_turn_end_keeps_the_events_that_follow_it_in_the_packet() {
    let mut decoder = rejecting_decoder();
    let mut turn = LiveTurn::default();
    let mut segmenter = segmenter(LiveMode::default());
    let (output, mut events) = mpsc::channel(4);
    turn.set_candidate(audio_window(8_000), &mut decoder);
    let packet = vec![
        SegmenterEvent::Ended,
        SegmenterEvent::Notify(LiveEvent::SpeechStarted { sample: 30_000 }),
    ];
    apply_events(packet, &mut turn, &mut decoder, &mut segmenter, &output)
        .await
        .unwrap();
    assert_eq!(events.try_recv().unwrap(), LiveEvent::UtteranceDiscarded);
    assert_eq!(
        events.try_recv().unwrap(),
        LiveEvent::SpeechStarted { sample: 30_000 }
    );
    assert!(events.try_recv().is_err());
}

#[tokio::test]
async fn a_rejected_turn_end_keeps_the_audio_held_for_the_next_utterance() {
    let mut decoder = rejecting_decoder();
    let mut turn = LiveTurn::default();
    let mut segmenter = segmenter(LiveMode::default());
    let (output, mut events) = mpsc::channel(4);
    segmenter.accept(vec![0.0; 1_000], false).unwrap();
    turn.set_candidate(audio_window(8_000), &mut decoder);
    apply_events(
        vec![SegmenterEvent::Ended],
        &mut turn,
        &mut decoder,
        &mut segmenter,
        &output,
    )
    .await
    .unwrap();
    assert_eq!(events.try_recv().unwrap(), LiveEvent::UtteranceDiscarded);
    assert_eq!(segmenter.held_samples(), 1_000);
}

#[tokio::test]
async fn a_rejected_rollover_drops_the_rest_of_its_open_utterance() {
    let mut decoder = rejecting_decoder();
    let mut turn = LiveTurn::default();
    let mut segmenter = segmenter(LiveMode::default());
    let (output, mut events) = mpsc::channel(4);
    let packet = vec![
        SegmenterEvent::Rollover(audio_window(8_000)),
        SegmenterEvent::Notify(LiveEvent::SpeechStopped { sample: 9_000 }),
        SegmenterEvent::Candidate(audio_window(4_000)),
    ];
    apply_events(packet, &mut turn, &mut decoder, &mut segmenter, &output)
        .await
        .unwrap();
    assert_eq!(events.try_recv().unwrap(), LiveEvent::UtteranceDiscarded);
    assert!(events.try_recv().is_err());
    assert!(turn.recognized_pause().is_none());
    assert!(!decoder.is_running());
}
