use std::time::Duration;

use super::{Playout, RATE};
use crate::{conversation::OutputPlayout, grpc::wire};

#[tokio::test]
async fn suspend_preserves_audio_and_stale_owner_cannot_resume_or_clear_a_reply() {
    let out = Playout::default();
    out.begin("next");
    out.enqueue(wire::ConversationAudioDelta {
        audio: vec![7, 0],
        sample_rate: RATE,
        response_id: "next".into(),
        sequence: 1,
    })
    .unwrap();
    out.suspend("next", 2);
    out.resume("next", 1);
    out.clear_and_snapshot("old");
    assert_eq!(out.frame().unwrap().pcm[0], 0);
    out.resume("next", 2);
    assert_eq!(out.frame().unwrap().pcm[0], 7);
    assert_eq!(out.frame().unwrap().pcm[0], 0);
}

#[test]
fn confirmed_clear_disarms_the_response_before_stale_pcm_can_arrive() {
    let out = Playout::default();
    let audio = wire::ConversationAudioDelta {
        audio: vec![7, 0],
        sample_rate: RATE,
        response_id: "cancelled".into(),
        sequence: 1,
    };
    out.begin("cancelled");
    out.enqueue(audio.clone()).unwrap();
    out.clear_and_snapshot("cancelled");
    out.enqueue(audio).unwrap();
    assert_eq!(out.frame().unwrap().pcm[0], 0);
}

#[tokio::test]
async fn completion_waits_for_the_last_expected_audio_to_be_sent() {
    let out = Playout::default();
    out.begin("reply");
    let mut drained = std::pin::pin!(out.drained("reply", 1));
    assert!(tokio::time::timeout(Duration::ZERO, drained.as_mut())
        .await
        .is_err());
    out.enqueue(wire::ConversationAudioDelta {
        audio: vec![7, 0],
        sample_rate: RATE,
        response_id: "reply".into(),
        sequence: 1,
    })
    .unwrap();
    assert!(tokio::time::timeout(Duration::ZERO, drained.as_mut())
        .await
        .is_err());
    let frame = out.frame().unwrap();
    assert_eq!(frame.pcm[0], 7);
    assert!(tokio::time::timeout(Duration::ZERO, drained.as_mut())
        .await
        .is_err());
    out.sent(&frame).unwrap();
    tokio::time::timeout(Duration::from_secs(1), drained)
        .await
        .unwrap();
}

#[test]
fn a_late_send_never_credits_the_replacement_and_padding_is_not_playout() {
    let out = Playout::default();
    let packet = |response: &str| wire::ConversationAudioDelta {
        audio: vec![7, 0],
        sample_rate: RATE,
        response_id: response.into(),
        sequence: 1,
    };
    out.begin("old");
    out.start_span("old", "Old.".into());
    out.size_span("old", 1);
    out.enqueue(packet("old")).unwrap();
    let late = out.frame().unwrap();
    assert_eq!(late.response_samples, 1);
    assert_eq!(out.clear_and_snapshot("old").unwrap().completed_text(), "");

    out.begin("next");
    out.start_span("next", "Next.".into());
    out.size_span("next", 2);
    out.enqueue(packet("next")).unwrap();
    let frame = out.frame().unwrap();
    out.sent(&late).unwrap();
    out.sent(&frame).unwrap();
    assert_eq!(out.clear_and_snapshot("next").unwrap().completed_text(), "");
}

#[test]
fn clearing_after_the_final_sent_sample_keeps_the_complete_span() {
    let out = Playout::default();
    out.begin("finished");
    out.start_span("finished", "Already sent.".into());
    out.size_span("finished", 1);
    out.enqueue(wire::ConversationAudioDelta {
        audio: vec![7, 0],
        sample_rate: RATE,
        response_id: "finished".into(),
        sequence: 1,
    })
    .unwrap();
    out.sent(&out.frame().unwrap()).unwrap();
    assert_eq!(
        out.clear_and_snapshot("finished").unwrap().completed_text(),
        "Already sent."
    );
}

#[tokio::test]
async fn a_peer_restart_releases_drain_without_crediting_an_abandoned_frame() {
    let out = Playout::default();
    out.begin("reply");
    out.start_span("reply", "Not sent.".into());
    out.size_span("reply", 1);
    out.enqueue(wire::ConversationAudioDelta {
        audio: vec![7, 0],
        sample_rate: RATE,
        response_id: "reply".into(),
        sequence: 1,
    })
    .unwrap();
    let _lost = out.frame().unwrap();
    out.sender_aborted();
    tokio::time::timeout(Duration::from_secs(1), out.drained("reply", 1))
        .await
        .unwrap();
    assert_eq!(
        out.clear_and_snapshot("reply").unwrap().completed_text(),
        ""
    );
}

#[test]
fn clearing_a_reply_counts_the_queued_samples_it_drops() {
    let out = Playout::default();
    out.begin("cancelled");
    out.enqueue(wire::ConversationAudioDelta {
        audio: vec![7, 0, 8, 0, 9, 0],
        sample_rate: RATE,
        response_id: "cancelled".into(),
        sequence: 1,
    })
    .unwrap();
    out.frame().unwrap();
    out.enqueue(wire::ConversationAudioDelta {
        audio: vec![1, 0, 2, 0],
        sample_rate: RATE,
        response_id: "cancelled".into(),
        sequence: 2,
    })
    .unwrap();
    assert_eq!(
        out.clear("other").map(|cleared| cleared.dropped_samples),
        None
    );
    assert_eq!(
        out.clear("cancelled")
            .map(|cleared| cleared.dropped_samples),
        Some(2)
    );
    assert_eq!(
        out.clear("cancelled")
            .map(|cleared| cleared.dropped_samples),
        None
    );
}
