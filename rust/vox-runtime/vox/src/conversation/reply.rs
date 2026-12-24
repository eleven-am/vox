//! The agent's side of a conversation: the active reply, the generations
//! already used, the interruption candidates that may hold the reply, and
//! what the user heard of the last reply that ended early.

mod commands;
mod interruption;
mod lifecycle;
mod response;
mod start;

use std::{collections::HashSet, future::pending, sync::Arc};

use tokio::{
    sync::mpsc,
    time::{sleep_until, Instant},
};
use vox_stt::EvidenceControl;

use self::response::Response;
pub(super) use self::response::{strong_non_echo, Identity, ResponseEvent};
use super::{settings::Settings, spoken_history::PendingResolution, OutputPlayout};
use crate::{grpc::wire::ConversationResponseSpokenText, synthesis::SessionVoice, Vox};

/// The replies of one conversation. Its methods are the only writers of the
/// active reply, its generation history, its interruption candidates and its
/// pending spoken-text resolution.
pub(super) struct Reply {
    vox: Arc<Vox>,
    voice: SessionVoice,
    playout: Option<Arc<dyn OutputPlayout>>,
    evidence: EvidenceControl,
    audio_rate: u32,
    allow_interruptions: bool,
    partial_interrupts: bool,
    trace_interruption: bool,
    tts_events: mpsc::Sender<ResponseEvent>,
    active: Option<Response>,
    generations: HashSet<String>,
    spoken: Option<PendingResolution>,
    next_candidate: u64,
}

/// The wait for a reply whose synthesis is done: until its last packet's
/// pacing slot passes and, with transport playout, until that packet played.
pub(super) struct PlayoutDrain {
    at: Instant,
    playout: Option<Arc<dyn OutputPlayout>>,
    response: String,
    through_sequence: u32,
}

impl PlayoutDrain {
    /// Resolves once `drain` finished; never resolves without one.
    pub(super) async fn wait(drain: Option<&Self>) {
        let Some(drain) = drain else {
            return pending().await;
        };
        sleep_until(drain.at).await;
        if let Some(playout) = &drain.playout {
            playout
                .drained(&drain.response, drain.through_sequence)
                .await;
        }
    }
}

impl Reply {
    /// The replies of a conversation configured with `settings`, synthesized
    /// in `voice` and sending their synthesis events to `tts_events`.
    pub(super) fn new(
        vox: Arc<Vox>,
        voice: SessionVoice,
        settings: &Settings,
        playout: Option<Arc<dyn OutputPlayout>>,
        evidence: EvidenceControl,
        tts_events: mpsc::Sender<ResponseEvent>,
    ) -> Self {
        Self {
            trace_interruption: vox.trace_interruptions,
            vox,
            voice,
            playout,
            evidence,
            audio_rate: settings.sample_rate,
            allow_interruptions: settings.allow_interruptions,
            partial_interrupts: settings.partial_interrupts,
            tts_events,
            active: None,
            generations: HashSet::new(),
            spoken: None,
            next_candidate: 0,
        }
    }

    /// Whether a reply is active.
    pub(super) fn is_active(&self) -> bool {
        self.active.is_some()
    }

    /// When the interruption candidate holding the active reply expires.
    pub(super) fn hold_deadline(&self) -> Option<Instant> {
        self.active
            .as_ref()
            .and_then(|response| response.candidate.as_ref())
            .and_then(response::Candidate::deadline)
    }

    /// When the active reply's next audio packet is due.
    pub(super) fn next_audio_at(&self) -> Option<Instant> {
        self.active.as_ref().map(Response::next_audio_at)
    }

    /// The playout wait of the active reply once its synthesis is done.
    pub(super) fn drain(&self) -> Option<PlayoutDrain> {
        let response = self
            .active
            .as_ref()
            .filter(|response| response.synthesis_done)?;
        Some(PlayoutDrain {
            at: response.next_audio_at(),
            playout: self.playout.clone(),
            response: response.id.response.clone(),
            through_sequence: response.last_sequence(),
        })
    }

    /// What the user heard of the last interrupted reply, once its
    /// resolution finishes; never resolves without a pending resolution.
    pub(super) async fn resolved_spoken_text(&mut self) -> ConversationResponseSpokenText {
        let spoken = PendingResolution::ready(self.spoken.as_mut()).await;
        self.spoken = None;
        spoken
    }
}
