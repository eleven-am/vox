use std::path::Path;

use serde_json::json;
use tokio::{sync::mpsc::Sender, task::JoinHandle, time::sleep};
use tonic::{transport::Channel, Streaming};

use super::{
    grpc_metrics::{control_pcm, play},
    next_reply, next_wire_reply, normalize, send_command, start_reply, timeout, to_pcm, wire,
    Command, ConversationServiceClient, Duration, Instant, ReceiverStream, Reply, SAMPLE_RATE,
};

type Commands = Sender<wire::ConverseClientMessage>;
type Replies = Streaming<wire::ConverseServerMessage>;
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
            head_start_ms,
        }
    }
}

struct PreparedReply {
    text: String,
    reused: bool,
    head_start_ms: u128,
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

async fn open(client: &mut ConversationServiceClient<Channel>) -> (Commands, Replies) {
    let (commands, requests) = tokio::sync::mpsc::channel(2);
    send_command(
        &commands,
        Command::SessionUpdate(wire::ConversationSessionUpdate {
            turn_previews: true,
            ..Default::default()
        }),
    )
    .await;
    let mut replies = client
        .converse(ReceiverStream::new(requests))
        .await
        .unwrap()
        .into_inner();
    let Reply::SessionCreated(event) = next_reply(&mut replies).await else {
        panic!("missing session creation");
    };
    assert!(event.turn_previews);
    (commands, replies)
}

pub(super) async fn check(client: &mut ConversationServiceClient<Channel>, root: &Path) {
    let initial = to_pcm(&root.join("original-7127-75947-0034-0.wav"));
    let continuation = control_pcm("Unless we make a different offer.").await;
    for (pause_ms, silence) in [(0, None), (1600, Some(1600)), (2000, Some(2000))] {
        let mut pcm = initial.clone();
        if let Some(silence) = silence {
            pcm.resize(pcm.len() + SAMPLE_RATE as usize * silence / 1000, 0);
            pcm.extend_from_slice(&continuation);
        }
        timeout(Duration::from_secs(22), check_case(client, &pcm, pause_ms))
            .await
            .expect("preview test timed out");
    }
}

async fn check_case(client: &mut ConversationServiceClient<Channel>, pcm: &[i16], pause_ms: u32) {
    let (commands, replies) = open(client).await;
    let start = Instant::now();
    let last_word = start + Duration::from_secs_f64(pcm.len() as f64 / f64::from(SAMPLE_RATE));
    let tail = SAMPLE_RATE as usize * 5;
    let feed = play(&commands, start, pcm, tail);
    tokio::pin!(feed);
    let agent = check_agent(&commands, replies, pause_ms, last_word);
    tokio::pin!(agent);
    tokio::select! {
        () = &mut agent => (),
        () = &mut feed => agent.await,
    }
}

async fn check_agent(commands: &Commands, mut replies: Replies, pause_ms: u32, last_word: Instant) {
    let mut agent = Agent::default();
    let mut early_reply_rejected = false;
    let mut final_text = None;
    while final_text.is_none() {
        match next_wire_reply(&mut replies).await {
            Reply::TurnPreview(preview) => {
                agent.preview(preview);
                if !early_reply_rejected {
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
    assert!(
        Instant::now() >= last_word,
        "final cut off the continuation"
    );
    assert!(early_reply_rejected);
    assert_eq!(agent.revoked, usize::from(pause_ms != 0));
    let final_text = final_text.unwrap();
    let mut expected = "it seems the king will not consent to it".to_owned();
    if pause_ms != 0 {
        expected.push_str(" unless we make a different offer");
    }
    assert_eq!(normalize(&final_text.transcript), expected);
    let reply = agent.committed(final_text, pause_ms).await;
    assert!(
        reply.reused && reply.head_start_ms >= 300,
        "no useful preview head start"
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
                return;
            }
            Reply::Error(event) => panic!("committed reply rejected: {}", event.code),
            _ => (),
        }
    }
}
