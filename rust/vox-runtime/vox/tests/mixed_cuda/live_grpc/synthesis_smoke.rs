//! Synthesis smoke: replies without input must play out audibly without starving the speaker buffer.

use crate::conversation_stream::{next_reply, send_command, start_reply};
use crate::live_grpc::audio_clock::{ms, FRAME};
use crate::live_grpc::call::{capture_audio, disconnect, open, open_conversation, Client, Replies};
use crate::live_grpc::ASSISTANT_TEXT;
use serde_json::json;
use std::time::Duration;
use tokio::time::{timeout, Instant};
use vox::grpc::wire;
use vox::grpc::wire::converse_client_message::Msg as Command;
use vox::grpc::wire::converse_server_message::Msg as Reply;
use vox::Vox;

const SPEAKER_PREFILL: Duration = Duration::from_millis(60);
const SPEAKER_SAMPLE_RATE: u32 = 48_000;
const STREAMED_CLAUSE: &str = "Before I send the report to everyone who worked on the project, ";

pub(crate) async fn check_synthesis(client: &mut Client, vox: &Vox) {
    for (name, text, minimum_seconds) in [
        ("short", "Hello. Can you hear me?".to_owned(), 1),
        (
            "previously_failed_sentence",
            ASSISTANT_TEXT.trim().to_owned(),
            2,
        ),
        ("sustained_reply", ASSISTANT_TEXT.repeat(3), 8),
    ] {
        println!(
            "VOX_LIVE_GRPC {}",
            json!({"kind": "synthesis_smoke_started", "case": name})
        );
        timeout(Duration::from_secs(30), async {
            let (commands, mut replies) = open_conversation(
                client,
                wire::ConversationSessionUpdate {
                    sample_rate: SPEAKER_SAMPLE_RATE,
                    ..Default::default()
                },
            )
            .await;
            let start = Instant::now();
            start_reply(&commands, name, text).await;
            let playout = observe_playout(&mut replies, name).await;
            let first_packet = playout.first_packet.expect("reply did not emit audio");
            println!(
                "VOX_LIVE_GRPC {}",
                json!({
                    "kind": "synthesis_smoke", "case": name, "response_id": playout.response,
                    "first_pcm_ms": ms(first_packet.duration_since(start)),
                    "playout_audio_ms": ms(playout.duration()),
                    "playout_underflow_ms": ms(playout.worst_underflow),
                })
            );
            assert!(playout.has_speech, "{name} did not emit audible speech");
            assert!(
                playout.duration() >= Duration::from_secs(minimum_seconds),
                "{name} emitted less audio than expected"
            );
            assert_eq!(
                playout.worst_underflow,
                Duration::ZERO,
                "{name} starved the 60 ms speaker buffer"
            );
            disconnect(commands, replies, vox).await;
        })
        .await
        .unwrap_or_else(|_| panic!("synthesis smoke {name} timed out"));
    }
    timeout(Duration::from_secs(30), check_streamed_clause(client, vox))
        .await
        .expect("streamed clause did not synthesize and complete");
}

#[derive(Default)]
struct Playout {
    response: String,
    first_packet: Option<Instant>,
    started: Option<Instant>,
    samples: usize,
    has_speech: bool,
    worst_underflow: Duration,
}

impl Playout {
    fn duration(&self) -> Duration {
        Duration::from_secs_f64(self.samples as f64 / f64::from(SPEAKER_SAMPLE_RATE))
    }

    fn observe(&mut self, received: Instant, samples: usize) {
        self.first_packet.get_or_insert(received);
        if let Some(started) = self.started {
            let queued_until = started + self.duration();
            self.worst_underflow = self
                .worst_underflow
                .max(received.saturating_duration_since(queued_until));
        }
        self.samples += samples;
        if self.started.is_none() && self.duration() >= SPEAKER_PREFILL {
            self.started = Some(received);
        }
    }
}

async fn observe_playout(replies: &mut Replies, generation: &str) -> Playout {
    let mut playout = Playout::default();
    let mut sequence = 0;
    loop {
        match next_reply(replies).await {
            Reply::ResponseCreated(event) => {
                assert_eq!(event.generation_id, generation);
                playout.response = event.response_id;
            }
            Reply::AudioDelta(event) => {
                let now = Instant::now();
                assert_eq!(event.response_id, playout.response);
                sequence += 1;
                assert_eq!(event.sequence, sequence);
                assert_eq!(event.sample_rate, SPEAKER_SAMPLE_RATE);
                assert!(!event.audio.is_empty() && event.audio.len() % 2 == 0);
                playout.observe(now, event.audio.len() / 2);
                playout.has_speech |= event
                    .audio
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .any(|sample| i16::from_le_bytes(*sample).unsigned_abs() >= 32);
            }
            Reply::ResponseDone(event) => {
                assert_eq!(event.generation_id, generation);
                assert_eq!(event.response_id, playout.response);
                return playout;
            }
            Reply::AudioSuspend(_) | Reply::AudioClear(_) | Reply::ResponseCancelled(_) => {
                panic!("a no-input reply was interrupted")
            }
            Reply::Error(event) => panic!("synthesis failed: {}", event.code),
            _ => (),
        }
    }
}

#[test]
fn playout_detects_late_packets_after_prefill_but_not_startup_delay() {
    let mut playout = Playout::default();
    let opening = Instant::now() + Duration::from_secs(2);
    let frame = SPEAKER_SAMPLE_RATE as usize / 50;
    for offset in [0, 25, 48, 85] {
        playout.observe(opening + Duration::from_millis(offset), frame);
    }
    assert_eq!(playout.worst_underflow, Duration::ZERO);
    playout.observe(opening + Duration::from_millis(140), frame);
    assert_eq!(playout.worst_underflow, Duration::from_millis(12));
}

async fn check_streamed_clause(client: &mut Client, vox: &Vox) {
    let (commands, mut replies) = open(client).await;
    let generation = "streamed_clause";
    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: generation.into(),
            ..Default::default()
        }),
    )
    .await;
    let start = Instant::now();
    send_command(
        &commands,
        Command::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation.into(),
            delta: STREAMED_CLAUSE.into(),
            ..Default::default()
        }),
    )
    .await;
    let (response, _) = capture_audio(&mut replies, FRAME).await;
    let first_pcm_ms = ms(start.elapsed());
    send_command(
        &commands,
        Command::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation.into(),
            delta: "I will check the numbers once more.".into(),
            ..Default::default()
        }),
    )
    .await;
    send_command(
        &commands,
        Command::ResponseCommit(wire::ConversationResponseCommit {
            generation_id: generation.into(),
        }),
    )
    .await;
    wait_for_synthesis_done(&mut replies, generation, &response).await;
    println!(
        "VOX_LIVE_GRPC {}",
        json!({"kind": "synthesis_smoke", "case": generation, "first_pcm_ms": first_pcm_ms,
            "first_pcm_before_commit": true, "response_id": response})
    );
    disconnect(commands, replies, vox).await;
}

pub(crate) async fn wait_for_synthesis_done(
    replies: &mut Replies,
    generation: &str,
    response: &str,
) {
    loop {
        match next_reply(replies).await {
            Reply::ResponseDone(event) => {
                assert_eq!(event.generation_id, generation);
                assert_eq!(event.response_id, response);
                return;
            }
            Reply::ResponseCancelled(event) => panic!("synthesis cancelled: {}", event.reason),
            _ => (),
        }
    }
}
