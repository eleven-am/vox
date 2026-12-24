//! Conversation lifecycle smoke: interruption, replacement, assistant echo and disconnect.

use crate::conversation_stream::{next_reply, send_command, start_reply};
use crate::transcript_text::normalize;
use crate::EXPECTED;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::{sleep_until, timeout, Instant};
use tokio_stream::wrappers::ReceiverStream;
use vox::grpc::wire;
use vox::grpc::wire::conversation_service_client::ConversationServiceClient;
use vox::grpc::wire::converse_client_message::Msg as Command;
use vox::grpc::wire::converse_server_message::Msg as Reply;
use vox::Vox;
use vox_stt::SAMPLE_RATE;

pub(crate) async fn check_conversation_lifecycle(
    client: &mut ConversationServiceClient<tonic::transport::Channel>,
    vox: &Vox,
    pcm: &[i16],
) {
    let (commands, requests) = mpsc::channel(2);
    send_command(
        &commands,
        Command::SessionUpdate(wire::ConversationSessionUpdate::default()),
    )
    .await;
    let mut replies = client
        .converse(ReceiverStream::new(requests))
        .await
        .unwrap()
        .into_inner();
    let Reply::SessionCreated(session) = next_reply(&mut replies).await else {
        panic!("missing session creation");
    };
    assert!(!session.turn_previews);

    let ((), initial) = tokio::join!(send_live_clip(&commands, pcm), final_text(&mut replies));
    assert_eq!(normalize(&initial), EXPECTED);

    start_reply(
        &commands,
        "g1",
        "This is the original assistant response. ".repeat(20),
    )
    .await;
    let old_response = loop {
        if let Reply::AudioDelta(audio) = next_reply(&mut replies).await {
            assert_eq!(audio.sample_rate, SAMPLE_RATE);
            break audio.response_id;
        }
    };
    let response = old_response.as_str();
    let read = async {
        let mut suspended = false;
        let mut cleared = false;
        loop {
            match next_reply(&mut replies).await {
                Reply::AudioSuspend(event) if event.response_id == response => suspended = true,
                Reply::AudioClear(event) if event.response_id == response => {
                    assert!(suspended, "hard cancel without speculative hold");
                    assert_eq!(event.reason, "interrupted");
                    cleared = true;
                }
                Reply::AudioDelta(event) if event.response_id == response => {
                    assert!(!cleared, "audio from cleared response");
                }
                Reply::TranscriptDone(event) => {
                    assert!(
                        cleared,
                        "agent received the turn before the old response was cleared"
                    );
                    assert!(event.preview_id.is_none(), "previews are opt-in");
                    return event.transcript;
                }
                Reply::TurnPreview(_) | Reply::TurnPreviewRevoked(_) => {
                    panic!("preview event without opt-in")
                }
                _ => (),
            }
        }
    };
    let ((), interrupted) = tokio::join!(send_live_clip(&commands, pcm), read);
    assert_eq!(normalize(&interrupted), EXPECTED);

    start_reply(&commands, "g2", "This is the replacement.".into()).await;
    let mut heard_new_response = false;
    loop {
        match next_reply(&mut replies).await {
            Reply::AudioDelta(event) => {
                assert_ne!(event.response_id, response);
                heard_new_response = true;
            }
            Reply::ResponseDone(event) if event.generation_id == "g2" => break,
            Reply::TurnPreview(_) | Reply::TurnPreviewRevoked(_) => {
                panic!("preview event without opt-in")
            }
            _ => (),
        }
    }
    assert!(heard_new_response);
    println!("VOX_LIVE_GRPC {{\"kind\":\"same_call_replacement_passed\"}}");

    start_reply(&commands, "echo", format!("{EXPECTED}. ").repeat(12)).await;
    let echo_response = first_audio(&mut replies).await;
    let read = async {
        let mut candidate = None;
        let mut resumed = false;
        loop {
            match next_reply(&mut replies).await {
                Reply::AudioSuspend(event) if event.response_id == echo_response => {
                    assert!(candidate.replace(event.candidate_id).is_none());
                }
                Reply::AudioResume(event) if event.response_id == echo_response => {
                    assert_eq!(candidate, Some(event.candidate_id));
                    resumed = true;
                }
                Reply::AudioDelta(event) if event.response_id == echo_response => {
                    assert!(candidate.is_none() || resumed, "PCM crossed the hold");
                }
                Reply::AudioClear(event) if event.response_id == echo_response => {
                    panic!("assistant echo cleared its own reply");
                }
                Reply::TranscriptDone(_) => panic!("assistant echo reached the agent"),
                Reply::InterruptionFalsePositive(event) if event.response_id == echo_response => {
                    assert!(resumed, "false positive did not release its hold");
                    break;
                }
                _ => (),
            }
        }
    };
    tokio::join!(send_live_clip(&commands, pcm), read);

    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: "superseding".into(),
            supersedes_generation_id: "echo".into(),
            ..Default::default()
        }),
    )
    .await;
    let mut cleared = false;
    let replacement = loop {
        match next_reply(&mut replies).await {
            Reply::AudioClear(event) if event.response_id == echo_response => {
                assert_eq!(event.superseded_by_generation_id, "superseding");
                cleared = true;
            }
            Reply::AudioDelta(event) if event.response_id == echo_response => {
                assert!(!cleared, "audio from superseded response");
            }
            Reply::ResponseCreated(event) if event.generation_id == "superseding" => {
                assert!(cleared);
                break event.response_id;
            }
            _ => (),
        }
    };
    let wait_for_hold = async {
        loop {
            match next_reply(&mut replies).await {
                Reply::AudioSuspend(event) if event.response_id == replacement => break,
                Reply::AudioDelta(event) if event.response_id == echo_response => {
                    panic!("audio from superseded response");
                }
                _ => (),
            }
        }
    };
    tokio::select! {
        _ = wait_for_hold => (),
        _ = send_live_clip(&commands, pcm) => panic!("missing candidate before disconnect"),
    }
    drop(replies);
    drop(commands);
    timeout(Duration::from_secs(3), async {
        while vox.stt.load().live_sessions != 0 || vox.kokoro().load().replies != 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("disconnect retained admission");
    println!("VOX_LIVE_GRPC {{\"kind\":\"disconnect_while_held_passed\"}}");
}

async fn final_text(stream: &mut tonic::Streaming<wire::ConverseServerMessage>) -> String {
    loop {
        match next_reply(stream).await {
            Reply::TranscriptDone(event) => {
                assert!(event.preview_id.is_none(), "previews are opt-in");
                assert!(event.words.is_empty(), "word timestamps are opt-in");
                return event.transcript;
            }
            Reply::TurnPreview(_) | Reply::TurnPreviewRevoked(_) => {
                panic!("preview event without opt-in")
            }
            _ => (),
        }
    }
}

async fn first_audio(stream: &mut tonic::Streaming<wire::ConverseServerMessage>) -> String {
    loop {
        if let Reply::AudioDelta(event) = next_reply(stream).await {
            assert_eq!(event.sample_rate, SAMPLE_RATE);
            return event.response_id;
        }
    }
}

async fn send_live_clip(commands: &mpsc::Sender<wire::ConverseClientMessage>, pcm: &[i16]) {
    let origin = Instant::now();
    let trailing = vec![0; SAMPLE_RATE as usize * 5];
    for (index, packet) in pcm.chunks(320).chain(trailing.chunks(320)).enumerate() {
        sleep_until(origin + Duration::from_millis((index as u64 + 1) * 20)).await;
        send_command(
            commands,
            Command::AudioAppend(wire::ConversationAudioAppend {
                pcm16: packet
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect(),
                sample_rate: SAMPLE_RATE,
            }),
        )
        .await;
    }
}
