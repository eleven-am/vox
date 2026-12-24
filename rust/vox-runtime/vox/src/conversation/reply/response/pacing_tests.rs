use std::time::Duration;

use sherpa_onnx::LinearResampler;
use tokio::{sync::mpsc, time::Instant};
use vox_stt::EvidenceRequest;
use vox_tts::Pcm;

use super::{test_support::response_with_text, Response};

fn send_pacing_frame(response: &mut Response, sent_at: Instant) {
    let frame = response
        .encode_audio(Pcm {
            samples: vec![0.1; 480],
            sample_rate: 24_000,
        })
        .unwrap()
        .unwrap();
    response.audio_sent(frame.audio.len() / 2, sent_at);
}

#[tokio::test]
async fn a_burst_of_deltas_is_queued_in_order_and_empty_deltas_are_rejected() {
    let mut response = response_with_text("");
    let (text, mut queued) = mpsc::unbounded_channel();
    response.text = Some(text);
    for index in 0..200 {
        response.delta(format!("word{index} ")).unwrap();
        assert!(response.delta(String::new()).is_err());
    }
    for index in 0..200 {
        assert_eq!(queued.recv().await.unwrap(), format!("word{index} "));
    }
    assert!(queued.try_recv().is_err());
    assert!(response.delta("x".repeat(4097)).is_err());
    assert!(response.commit());
    assert!(response.delta("late".into()).is_err());
}

#[tokio::test]
async fn rtc_span_boundary_counts_resampled_audio_including_the_final_tail() {
    let mut response = response_with_text("First. Second.");
    response.audio_rate = 48_000;
    response.resampler = LinearResampler::create(24_000, 48_000);
    assert!(response.resampler.is_some());
    let mut sent = 0;
    for size in [480, 211, 480, 473] {
        if let Some(packet) = response
            .encode_audio(Pcm {
                samples: vec![0.1; size],
                sample_rate: 24_000,
            })
            .unwrap()
        {
            sent += packet.audio.len() / 2;
        }
    }
    if let Some(tail) = response.flush_audio().unwrap() {
        sent += tail.audio.len() / 2;
    }
    assert_eq!(
        sent as u64,
        response.playout_boundary(480 + 211 + 480 + 473)
    );
    assert_eq!(response.playout_boundary(480 + 211), 1_382);
}

#[tokio::test]
async fn scheduling_jitter_does_not_accumulate_over_a_continuous_reply() {
    let mut response = response_with_text("A long reply.");
    let frame = Duration::from_millis(20);
    let start = response.next_audio_at() + Duration::from_millis(200);
    for index in 0..50 {
        let scheduled = start + frame * index;
        let sent = if index == 0 {
            scheduled
        } else {
            scheduled + Duration::from_millis(2)
        };
        send_pacing_frame(&mut response, sent);
        assert_eq!(response.next_audio_at(), scheduled + frame);
    }
}

#[tokio::test]
async fn late_synthesis_does_not_send_a_burst_to_recover_missed_time() {
    let mut response = response_with_text("The next phrase took longer.");
    let frame = Duration::from_millis(20);
    let start = response.next_audio_at();
    send_pacing_frame(&mut response, start);
    let delayed = start + Duration::from_millis(200);
    send_pacing_frame(&mut response, delayed);
    assert_eq!(response.next_audio_at(), delayed + frame);
    send_pacing_frame(&mut response, delayed + frame + Duration::from_millis(1));
    assert_eq!(response.next_audio_at(), delayed + frame * 2);
}

#[tokio::test]
async fn releasing_a_hold_discards_a_stale_deadline_but_preserves_pending_playout() {
    let mut response = response_with_text("Continue the interrupted reply.");
    let stale = Instant::now() - Duration::from_secs(1);
    response.next_audio = stale;
    assert!(response.begin_candidate(EvidenceRequest {
        speech_start: 512,
        candidate_id: 7,
    }));
    let resumed = Instant::now();
    assert_eq!(response.release_hold(), Some(7));
    assert!(response.next_audio_at() >= resumed);

    let upcoming = Instant::now() + Duration::from_secs(1);
    response.next_audio = upcoming;
    response.candidate = None;
    assert!(response.begin_candidate(EvidenceRequest {
        speech_start: 1024,
        candidate_id: 8,
    }));
    assert_eq!(response.release_hold(), Some(8));
    assert_eq!(response.next_audio_at(), upcoming);
}
