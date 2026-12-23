//! The state of one configured conversation and the loop that drives it.

use std::{collections::HashSet, future::pending, sync::Arc};

use tokio::{
    sync::mpsc,
    time::{sleep_until, Instant},
};
use vox_stt::{EvidenceControl, LiveOutput};

use super::{
    audio_feed::AudioFeed,
    error::Error,
    events::Sink,
    final_transcript::PendingTranscript,
    response::{self, Response, ResponseEvent},
    settings::Settings,
    spoken_history::PendingResolution,
    turn::TurnText,
    OutputPlayout,
};
use crate::{
    grpc::wire::{
        self, converse_client_message::Msg as Command, converse_server_message::Msg as Event,
    },
    synthesis::SessionVoice,
    Vox,
};

/// The conversation state reported to the client in `turn.state_changed`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Idle,
    Listening,
    Thinking,
    Speaking,
    Interrupted,
}

impl State {
    fn name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Listening => "listening",
            Self::Thinking => "thinking",
            Self::Speaking => "speaking",
            Self::Interrupted => "interrupted",
        }
    }
}

/// One configured conversation: its engines, the active response, the user's
/// turn and the output stream to the client.
pub(super) struct Session {
    pub(super) vox: Arc<Vox>,
    pub(super) settings: Settings,
    pub(super) voice: SessionVoice,
    pub(super) playout: Option<Arc<dyn OutputPlayout>>,
    pub(super) output: Sink,
    pub(super) evidence: EvidenceControl,
    pub(super) tts_events: mpsc::Sender<ResponseEvent>,
    pub(super) state: State,
    pub(super) response: Option<Response>,
    pub(super) spoken: Option<PendingResolution>,
    pub(super) pending_transcript: Option<PendingTranscript>,
    pub(super) generations: HashSet<String>,
    pub(super) next_candidate: u64,
    pub(super) turn: TurnText,
    pub(super) trace_interruption: bool,
}

impl Session {
    /// Serves client commands, recognition events and synthesized audio until
    /// the client closes its commands and every pending result is delivered.
    pub(super) async fn drive(
        &mut self,
        mut commands: mpsc::Receiver<Option<Command>>,
        audio: &mut AudioFeed,
        mut stt: LiveOutput,
        mut tts: mpsc::Receiver<ResponseEvent>,
    ) -> Result<(), Error> {
        let mut eof = false;
        let mut stt_done = false;
        let mut pending_pcm = None;
        loop {
            if eof && stt_done && self.response.is_none() && self.pending_transcript.is_none() {
                self.flush_spoken_history().await?;
                return Ok(());
            }
            let deadline = self
                .response
                .as_ref()
                .and_then(|response| response.candidate.as_ref())
                .and_then(response::Candidate::deadline);
            let next_audio = self.response.as_ref().map(Response::next_audio_at);
            let draining = self
                .response
                .as_ref()
                .filter(|response| response.synthesis_done);
            let drain_done = draining.is_some();
            let playout = self.playout.clone();
            let drain_response =
                draining.map(|response| (response.id.response.clone(), response.last_sequence()));
            let has_pcm = pending_pcm.is_some();
            tokio::select! {
                biased;
                speech = stt.next_event(), if !stt_done => match speech {
                    Ok(Some(event)) => self.speech(event).await?,
                    Ok(None) => stt_done = true,
                    Err(error) => {
                        self.terminate("session_failed", "").await?;
                        self.flush_spoken_history().await?;
                        self.emit(super::command_error("session_failed", &error.to_string(), "")).await?;
                        return Ok(());
                    }
                },
                _ = wait_deadline(deadline) => self.resume_candidate_audio().await?,
                Some(spoken) = PendingResolution::ready(self.spoken.as_mut()) => {
                    self.spoken.take();
                    self.emit(Event::ResponseSpokenText(spoken)).await?;
                }
                metadata = PendingTranscript::ready(self.pending_transcript.as_mut()) => {
                    if let Some(transcript) = self.pending_transcript.take() {
                        self.publish_final_transcript(transcript.finish(metadata)).await?;
                    }
                }
                _ = wait_for_response_playout(next_audio, playout.as_deref(), drain_response.as_ref()), if deadline.is_none() && drain_done => self.finish_response().await?,
                event = receive_audio(next_audio, &mut tts), if deadline.is_none() && !drain_done => if let Some(event) = event { self.audio(event).await?; },
                result = audio.flush_pending(&mut pending_pcm), if has_pcm => result?,
                command = commands.recv(), if !eof && !has_pcm => match command {
                    Some(Some(Command::AudioAppend(packet))) => {
                        match AudioFeed::decode_packet(packet, self.settings.sample_rate) {
                            Ok(pcm) => pending_pcm = Some(pcm),
                            Err(error) => self.error("command_invalid", error, "").await?,
                        }
                    }
                    Some(command) => self.command(command).await?,
                    None => { eof = true; audio.finish(); self.commit_active().await?; }
                },
            }
        }
    }

    async fn command(&mut self, command: Option<Command>) -> Result<(), Error> {
        match command {
            Some(Command::AudioAppend(_)) => {
                Err(Error::Internal("PCM input was not routed".into()))
            }
            Some(Command::ResponseStart(command)) => self.start(command).await,
            Some(Command::ResponseDelta(command)) => self.delta(command).await,
            Some(Command::ResponseCommit(command)) => self.commit(&command.generation_id).await,
            Some(Command::ResponseCancel(command)) => self.cancel(&command.generation_id).await,
            Some(Command::ResponseReplaceText(command)) => self.replace(command).await,
            Some(Command::SessionUpdate(_)) => {
                self.error("command_invalid", "session already configured", "")
                    .await
            }
            None => {
                self.error("command_invalid", "unknown message kind", "")
                    .await
            }
        }
    }

    /// Moves to `next` and reports the change, unless the session is already there.
    pub(super) async fn transition(&mut self, next: State) -> Result<(), Error> {
        if self.state == next {
            return Ok(());
        }
        let previous = std::mem::replace(&mut self.state, next);
        self.emit(Event::StateChanged(wire::ConversationStateChanged {
            state: next.name().into(),
            previous_state: previous.name().into(),
        }))
        .await
    }
}

async fn wait_deadline(deadline: Option<Instant>) {
    if let Some(deadline) = deadline {
        sleep_until(deadline).await;
    } else {
        pending::<()>().await;
    }
}

async fn wait_for_response_playout(
    deadline: Option<Instant>,
    playout: Option<&dyn OutputPlayout>,
    response: Option<&(String, u32)>,
) {
    wait_deadline(deadline).await;
    if let (Some(playout), Some((response, sequence))) = (playout, response) {
        playout.drained(response, *sequence).await;
    }
}

async fn receive_audio(
    deadline: Option<Instant>,
    audio: &mut mpsc::Receiver<ResponseEvent>,
) -> Option<ResponseEvent> {
    wait_deadline(deadline).await;
    audio.recv().await
}
