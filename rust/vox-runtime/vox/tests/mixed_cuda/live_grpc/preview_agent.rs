//! Turn-preview agent: drafts must be released only by a matching final and aborted on revocation.

use crate::audio_fixture::to_pcm;
use crate::conversation_stream::{next_reply, next_wire_reply, send_command, start_reply};
use crate::live_grpc::call::{open_with_preview_mode, play, Commands, Replies};
use crate::live_grpc::control_speech::control_pcm;
use crate::transcript_text::normalize;
use serde_json::json;
use std::path::Path;
use std::time::Duration;
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout, Instant};
use tonic::transport::Channel;
use vox::grpc::wire;
use vox::grpc::wire::conversation_service_client::ConversationServiceClient;
use vox::grpc::wire::converse_client_message::Msg as Command;
use vox::grpc::wire::converse_server_message::Msg as Reply;
use vox_stt::SAMPLE_RATE;

const DRAFT_TIME: Duration = Duration::from_millis(1600);

struct Draft {
    preview: wire::ConversationTurnPreview,
    started: Instant,
    work: JoinHandle<String>,
}

impl Draft {
    fn start(preview: wire::ConversationTurnPreview) -> Self {
        Self {
            work: tokio::spawn(prepare(preview.transcript.clone())),
            preview,
            started: Instant::now(),
        }
    }

    fn matches(&self, final_text: &wire::ConversationTranscriptDone) -> bool {
        final_text.preview_id == Some(self.preview.preview_id)
            && final_text.transcript == self.preview.transcript
    }

    async fn cancel(mut self) -> bool {
        self.work.abort();
        match (&mut self.work).await {
            Ok(_) => false,
            Err(error) => {
                assert!(error.is_cancelled());
                true
            }
        }
    }
}

impl Drop for Draft {
    fn drop(&mut self) {
        self.work.abort();
    }
}

async fn prepare(text: String) -> String {
    sleep(DRAFT_TIME).await;
    format!("I heard: {text}")
}

#[derive(Default)]
struct Agent {
    draft: Option<Draft>,
    revoked: usize,
    cancelled: usize,
}

impl Agent {
    fn preview(&mut self, preview: wire::ConversationTurnPreview) {
        assert!(
            self.draft.is_none(),
            "new preview before earlier draft was retired"
        );
        self.draft = Some(Draft::start(preview));
    }

    async fn revoke(&mut self, id: u64) {
        let draft = self.draft.take().expect("revoked an unknown preview");
        assert_eq!(draft.preview.preview_id, id);
        self.cancelled += usize::from(draft.cancel().await);
        self.revoked += 1;
    }

    async fn committed(
        &mut self,
        final_text: wire::ConversationTranscriptDone,
        pause_ms: u32,
    ) -> PreparedReply {
        let received = Instant::now();
        let mut reused = false;
        let mut head_start_ms = 0;
        let reply = match self.draft.take() {
            Some(mut draft) if draft.matches(&final_text) => {
                reused = true;
                head_start_ms = received.duration_since(draft.started).as_millis();
                (&mut draft.work).await.expect("draft did not complete")
            }
            draft => {
                if let Some(draft) = draft {
                    draft.cancel().await;
                }
                prepare(final_text.transcript).await
            }
        };
        println!(
            "VOX_LIVE_GRPC {}",
            json!({"kind": "preview_agent", "pause_ms": pause_ms, "reused": reused, "revoked": self.revoked,
                "cancelled_in_flight": self.cancelled,
                "head_start_ms": head_start_ms, "final_to_draft_ready_ms": received.elapsed().as_millis()})
        );
        PreparedReply {
            text: reply,
            reused,
        }
    }
}

struct PreparedReply {
    text: String,
    reused: bool,
}

#[tokio::test]
async fn final_mismatch_cannot_release_an_earlier_draft() {
    let mut agent = Agent::default();
    agent.preview(wire::ConversationTurnPreview {
        preview_id: 7,
        transcript: "Do it today.".into(),
        ..Default::default()
    });
    let prepared = agent
        .committed(
            wire::ConversationTranscriptDone {
                preview_id: Some(7),
                transcript: "Do it tomorrow.".into(),
                ..Default::default()
            },
            0,
        )
        .await;
    assert!(!prepared.reused);
    assert_eq!(prepared.text, "I heard: Do it tomorrow.");
}

#[tokio::test]
async fn revocation_aborts_an_in_flight_draft() {
    let mut agent = Agent::default();
    agent.preview(wire::ConversationTurnPreview {
        preview_id: 7,
        transcript: "Do it today.".into(),
        ..Default::default()
    });
    agent.revoke(7).await;
    assert_eq!(agent.revoked, 1);
    assert_eq!(agent.cancelled, 1);
    assert!(agent.draft.is_none());
}

pub(crate) async fn check(client: &mut ConversationServiceClient<Channel>, root: &Path) -> bool {
    let initial = to_pcm(&root.join("original-7127-75947-0034-0.wav"));
    let continuation = control_pcm("Unless we make a different offer.").await;
    let mut passed = true;
    for (pause_ms, silence) in [(0, None), (1600, Some(1600)), (2000, Some(2000))] {
        let mut pcm = initial.clone();
        if let Some(silence) = silence {
            pcm.resize(pcm.len() + SAMPLE_RATE as usize * silence / 1000, 0);
            pcm.extend_from_slice(&continuation);
        }
        for previews in [false, true] {
            passed &= timeout(
                Duration::from_secs(22),
                check_case(client, &pcm, pause_ms, previews),
            )
            .await
            .expect("preview test timed out");
        }
    }
    passed
}

async fn check_case(
    client: &mut ConversationServiceClient<Channel>,
    pcm: &[i16],
    pause_ms: u32,
    previews: bool,
) -> bool {
    let (commands, replies) = open_with_preview_mode(client, previews).await;
    let start = Instant::now();
    let last_word = start + Duration::from_secs_f64(pcm.len() as f64 / f64::from(SAMPLE_RATE));
    let tail = SAMPLE_RATE as usize * 5;
    let feed = play(&commands, start, pcm, tail);
    tokio::pin!(feed);
    let agent = check_agent(&commands, replies, pause_ms, last_word, previews);
    tokio::pin!(agent);
    tokio::select! {
        passed = &mut agent => passed,
        () = &mut feed => agent.await,
    }
}

async fn check_agent(
    commands: &Commands,
    mut replies: Replies,
    pause_ms: u32,
    last_word: Instant,
    previews: bool,
) -> bool {
    let mut agent = Agent::default();
    let mut early_reply_rejected = false;
    let mut early_reply_requested = false;
    let mut final_text = None;
    while final_text.is_none() {
        match next_wire_reply(&mut replies).await {
            Reply::TurnPreview(preview) => {
                assert!(previews, "preview was emitted without opt-in");
                agent.preview(preview);
                if pause_ms != 0 && !early_reply_requested {
                    early_reply_requested = true;
                    send_command(
                        commands,
                        Command::ResponseStart(wire::ConversationResponseStart {
                            generation_id: "too-early".into(),
                            ..Default::default()
                        }),
                    )
                    .await;
                }
            }
            Reply::TurnPreviewRevoked(event) => agent.revoke(event.preview_id).await,
            Reply::Error(event) => {
                assert_eq!(event.code, "response_rejected_user_speech");
                assert_eq!(event.generation_id, "too-early");
                early_reply_rejected = true;
            }
            Reply::TranscriptDone(event) => final_text = Some(event),
            Reply::ResponseCreated(_) | Reply::AudioDelta(_) => panic!("played before final"),
            _ => (),
        }
    }
    if Instant::now() < last_word {
        println!(
            "VOX_LIVE_GRPC {}",
            json!({"kind": "preview_agent_cutoff", "pause_ms": pause_ms, "previews":previews})
        );
        return false;
    }
    if previews && pause_ms != 0 {
        assert!(
            early_reply_rejected,
            "held turn allowed a reply before its final"
        );
    }
    assert_eq!(agent.revoked, usize::from(previews && pause_ms != 0));
    let final_text = final_text.unwrap();
    let mut expected = "it seems the king will not consent to it".to_owned();
    if pause_ms != 0 {
        expected.push_str(" unless we make a different offer");
    }
    assert_eq!(normalize(&final_text.transcript), expected);
    let preview_id = final_text.preview_id;
    let reply = agent.committed(final_text, pause_ms).await;
    assert_eq!(
        reply.reused,
        preview_id.is_some(),
        "final advertised an unusable preview"
    );
    start_reply(commands, "committed", reply.text).await;
    let mut response_id = None;
    loop {
        match next_reply(&mut replies).await {
            Reply::ResponseCreated(event) => {
                assert_eq!(event.generation_id, "committed");
                response_id = Some(event.response_id);
            }
            Reply::AudioDelta(packet) => {
                assert_eq!(response_id.as_deref(), Some(packet.response_id.as_str()));
                println!(
                    "VOX_LIVE_GRPC {}",
                    json!({
                        "kind": "preview_agent_first_audio", "pause_ms": pause_ms,
                        "previews": previews, "reused": reply.reused,
                        "last_word_to_first_pcm_ms": last_word.elapsed().as_millis(),
                    })
                );
                return true;
            }
            Reply::Error(event) => panic!("committed reply rejected: {}", event.code),
            _ => (),
        }
    }
}
