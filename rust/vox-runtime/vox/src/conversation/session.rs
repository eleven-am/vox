//! One configured conversation: the loop that serves the client, recognition
//! and synthesis, and the coordination of the user's turn with the replies.

mod final_transcript;
mod speech;

use std::{future::pending, sync::Arc};

use tokio::{
    sync::mpsc,
    time::{sleep_until, Instant},
};
use vox_stt::LiveOutput;

use self::final_transcript::PendingTranscript;
use super::{
    audio_feed::AudioFeed,
    error::Error,
    events::{command_error, Client},
    reply::{PlayoutDrain, Reply, ResponseEvent},
    settings::Settings,
    turn::TurnText,
};
use crate::{
    grpc::wire::{converse_client_message::Msg as Command, converse_server_message::Msg as Event},
    Vox,
};

/// One configured conversation. It owns the user's turn and its pending
/// final transcript, and coordinates them with the client and the replies,
/// which own their own state.
pub(super) struct Session {
    vox: Arc<Vox>,
    settings: Settings,
    client: Client,
    reply: Reply,
    turn: TurnText,
    pending_transcript: Option<PendingTranscript>,
}

impl Session {
    /// A conversation with no turn in progress, reporting to `client`.
    pub(super) fn new(vox: Arc<Vox>, settings: Settings, client: Client, reply: Reply) -> Self {
        Self {
            vox,
            settings,
            client,
            reply,
            turn: TurnText::default(),
            pending_transcript: None,
        }
    }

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
            if eof && stt_done && !self.reply.is_active() && self.pending_transcript.is_none() {
                self.reply.flush_spoken_history(&self.client).await?;
                return Ok(());
            }
            let deadline = self.reply.hold_deadline();
            let next_audio = self.reply.next_audio_at();
            let drain = self.reply.drain();
            let drain_done = drain.is_some();
            let has_pcm = pending_pcm.is_some();
            tokio::select! {
                biased;
                speech = stt.next_event(), if !stt_done => match speech {
                    Ok(Some(event)) => self.speech(event).await?,
                    Ok(None) => stt_done = true,
                    Err(error) => {
                        self.reply.terminate(&self.client, "session_failed", "").await?;
                        self.reply.flush_spoken_history(&self.client).await?;
                        self.client.emit(command_error("session_failed", &error.to_string(), "")).await?;
                        return Ok(());
                    }
                },
                _ = wait_deadline(deadline) => self.reply.resume_candidate_audio(&self.client).await?,
                spoken = self.reply.resolved_spoken_text() => {
                    self.client.emit(Event::ResponseSpokenText(spoken)).await?;
                }
                metadata = PendingTranscript::ready(self.pending_transcript.as_mut()) => {
                    if let Some(transcript) = self.pending_transcript.take() {
                        self.publish_final_transcript(transcript.finish(metadata)).await?;
                    }
                }
                _ = PlayoutDrain::wait(drain.as_ref()), if deadline.is_none() && drain_done => self.finish_reply().await?,
                event = receive_audio(next_audio, &mut tts), if deadline.is_none() && !drain_done => if let Some(event) = event {
                    self.reply.audio(&mut self.client, event, self.turn.idle_state()).await?;
                },
                result = audio.flush_pending(&mut pending_pcm), if has_pcm => result?,
                command = commands.recv(), if !eof && !has_pcm => match command {
                    Some(Some(Command::AudioAppend(packet))) => {
                        match AudioFeed::decode_packet(packet, self.settings.sample_rate) {
                            Ok(pcm) => pending_pcm = Some(pcm),
                            Err(error) => self.client.error("command_invalid", error, "").await?,
                        }
                    }
                    Some(command) => self.command(command).await?,
                    None => { eof = true; audio.finish(); self.reply.commit_active(&self.client).await?; }
                },
            }
        }
    }

    async fn command(&mut self, command: Option<Command>) -> Result<(), Error> {
        let user_turn_open = self.user_turn_open();
        match command {
            Some(Command::AudioAppend(_)) => {
                Err(Error::Internal("PCM input was not routed".into()))
            }
            Some(Command::ResponseStart(command)) => {
                self.reply
                    .start(&mut self.client, command, user_turn_open)
                    .await
            }
            Some(Command::ResponseDelta(command)) => self.reply.delta(&self.client, command).await,
            Some(Command::ResponseCommit(command)) => {
                self.reply
                    .commit(&self.client, &command.generation_id)
                    .await
            }
            Some(Command::ResponseCancel(command)) => {
                self.reply
                    .cancel(
                        &mut self.client,
                        &command.generation_id,
                        self.turn.idle_state(),
                    )
                    .await
            }
            Some(Command::ResponseReplaceText(command)) => {
                self.reply
                    .replace(&mut self.client, command, user_turn_open)
                    .await
            }
            Some(Command::SessionUpdate(_)) => {
                self.client
                    .error("command_invalid", "session already configured", "")
                    .await
            }
            None => {
                self.client
                    .error("command_invalid", "unknown message kind", "")
                    .await
            }
        }
    }

    /// Whether the user's turn is open or its final transcript is pending,
    /// so that a reply would answer a turn the user has not finished.
    fn user_turn_open(&self) -> bool {
        self.turn.is_in_progress() || self.pending_transcript.is_some()
    }

    async fn finish_reply(&mut self) -> Result<(), Error> {
        let retired = self
            .reply
            .finish(&mut self.client, self.turn.idle_state())
            .await?;
        if let Some(reply) = retired {
            self.turn.retired_reply = Some(reply);
        }
        Ok(())
    }
}

async fn wait_deadline(deadline: Option<Instant>) {
    if let Some(deadline) = deadline {
        sleep_until(deadline).await;
    } else {
        pending::<()>().await;
    }
}

async fn receive_audio(
    deadline: Option<Instant>,
    audio: &mut mpsc::Receiver<ResponseEvent>,
) -> Option<ResponseEvent> {
    wait_deadline(deadline).await;
    audio.recv().await
}
