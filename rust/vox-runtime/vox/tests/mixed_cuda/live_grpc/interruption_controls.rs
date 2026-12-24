//! Interruption controls: stop requests, holds across pauses, cancellation and brief noise.

use crate::conversation_stream::{next_reply, send_command, start_reply};
use crate::live_grpc::audio_clock::{audio_time, FRAME, TAIL};
use crate::live_grpc::call::{capture_audio, disconnect, open, open_with_policy, play, Client};
use crate::live_grpc::control_speech::control_pcm;
use crate::live_grpc::overlap::{observe_overlap, report_overlap, Overlap};
use crate::live_grpc::synthesis_smoke::wait_for_synthesis_done;
use crate::live_grpc::turn_events::read_turn_events;
use crate::live_grpc::ASSISTANT_TEXT;
use crate::transcript_text::words;
use std::time::Duration;
use tokio::time::{timeout, Instant};
use vox::grpc::wire;
use vox::grpc::wire::converse_client_message::Msg as Command;
use vox::grpc::wire::converse_server_message::Msg as Reply;
use vox::Vox;
use vox_stt::SAMPLE_RATE;

const CONTINUATION_TEST_PAUSE_MS: usize = 480;

pub(crate) async fn check_overlap_before_first_audio(client: &mut Client, vox: &Vox, stop: &[i16]) {
    let (commands, mut replies) = open(client).await;
    let generation = "unspoken_reply";
    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: generation.into(),
            ..Default::default()
        }),
    )
    .await;
    let response = loop {
        if let Reply::ResponseCreated(event) = next_reply(&mut replies).await {
            assert_eq!(event.generation_id, generation);
            break event.response_id;
        }
    };
    send_command(
        &commands,
        Command::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation.into(),
            delta: "This is the next stop".into(),
            ..Default::default()
        }),
    )
    .await;
    let outcome = observe_overlap(&commands, &mut replies, &response, stop).await;
    report_overlap("before_first_audio", "stop", stop, Some("Stop."), &outcome);
    assert!(outcome.cleared_cleanly(), "unspoken reply was not cleared");
    assert!(outcome.has_correct_final("Stop.", stop.len()));
    assert_eq!(outcome.reply_frames, 0, "unspoken reply emitted audio");
    disconnect(commands, replies, vox).await;
}

pub(crate) async fn check_cancel_during_user_pause(client: &mut Client, vox: &Vox, speech: &[i16]) {
    let (commands, mut replies) = open(client).await;
    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: "old_reply".into(),
            allow_interruptions: Some(false),
            ..Default::default()
        }),
    )
    .await;
    assert!(
        matches!(next_reply(&mut replies).await, Reply::ResponseCreated(event) if event.generation_id == "old_reply")
    );
    let wait_for_pause = async {
        loop {
            match next_reply(&mut replies).await {
                Reply::SpeechStopped(_) => return,
                Reply::TranscriptDone(_) => panic!("the user turn already committed"),
                _ => (),
            }
        }
    };
    tokio::select! {
        biased;
        _ = wait_for_pause => (),
        _ = play(&commands, Instant::now(), speech, TAIL) => panic!("no user speech pause"),
    }
    send_command(
        &commands,
        Command::ResponseCancel(wire::ConversationResponseCancel {
            generation_id: "old_reply".into(),
        }),
    )
    .await;
    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: "too_soon".into(),
            ..Default::default()
        }),
    )
    .await;
    let rejection = timeout(Duration::from_secs(3), async {
        let mut old_cancelled = false;
        loop {
            match replies.message().await.unwrap().unwrap().msg.unwrap() {
                Reply::ResponseCancelled(event) => {
                    assert_eq!(event.generation_id, "old_reply");
                    assert_eq!(event.reason, "client_cancelled");
                    old_cancelled = true;
                }
                Reply::Error(error) => {
                    assert!(old_cancelled, "old reply was not canceled");
                    return error;
                }
                Reply::ResponseCreated(_) => {
                    panic!("cancel reopened reply admission before the user's final")
                }
                Reply::TranscriptDone(_) => panic!("pause committed without enough silence"),
                _ => (),
            }
        }
    })
    .await
    .expect("premature reply did not resolve");
    assert_eq!(rejection.generation_id, "too_soon");
    assert_eq!(rejection.code, "response_rejected_user_speech");
    assert!(rejection.recoverable);
    let start = Instant::now();
    let ((), events) = tokio::join!(
        play(&commands, start, &[], TAIL),
        read_turn_events(&mut replies, start + audio_time(TAIL)),
    );
    assert!(
        matches!(events.finals.as_slice(), [event] if words(&event.text).as_slice() == ["stop"])
    );
    start_reply(&commands, "after_final", "I heard you.".into()).await;
    timeout(Duration::from_secs(5), async {
        let (response, _) = capture_audio(&mut replies, FRAME).await;
        wait_for_synthesis_done(&mut replies, "after_final", &response).await;
    })
    .await
    .expect("reply after final did not finish");
    disconnect(commands, replies, vox).await;
}

pub(crate) async fn check_hold_across_user_pause(client: &mut Client, vox: &Vox) {
    let mut pcm = control_pcm("Take.").await;
    pcm.resize(
        pcm.len() + SAMPLE_RATE as usize * CONTINUATION_TEST_PAUSE_MS / 1000,
        0,
    );
    pcm.extend(control_pcm("The first left.").await);
    let (commands, mut replies) = open_with_policy(
        client,
        Some(wire::ConversationTurnPolicy {
            partial_interrupts: Some(false),
            ..Default::default()
        }),
    )
    .await;
    start_reply(&commands, "continued_hold", ASSISTANT_TEXT.repeat(16)).await;
    let (response, _) = capture_audio(&mut replies, FRAME).await;
    let observation = observe_overlap(&commands, &mut replies, &response, &pcm).await;
    report_overlap(
        "hold_across_user_pause",
        "continued_hold",
        &pcm,
        Some("Take the first left."),
        &observation,
    );
    assert_eq!(
        observation.speech_starts, 2,
        "fixture did not resume speech"
    );
    assert_eq!(
        observation.suspends, 1,
        "continuing speech opened another hold"
    );
    assert_eq!(observation.resumes_at_second_onset, Some(0));
    assert_eq!(
        observation.resumes, 1,
        "the original hold must still time out"
    );
    assert!(
        observation
            .longest_resumed_hold
            .is_some_and(|hold| { hold < Duration::from_millis(1500) }),
        "continuing speech restarted the hold deadline"
    );
    assert!(observation.cleared_cleanly());
    assert!(observation.has_correct_final("Take the first left.", pcm.len()));
    disconnect(commands, replies, vox).await;
}

pub(crate) async fn run_control(
    client: &mut Client,
    vox: &Vox,
    name: &str,
    pcm: &[i16],
    expected: Option<&str>,
) -> Overlap {
    let (commands, mut replies) = open(client).await;
    start_reply(&commands, name, ASSISTANT_TEXT.repeat(16)).await;
    let (response, _) = capture_audio(&mut replies, FRAME).await;
    let outcome = observe_overlap(&commands, &mut replies, &response, pcm).await;
    report_overlap(name, name, pcm, expected, &outcome);
    disconnect(commands, replies, vox).await;
    outcome
}
