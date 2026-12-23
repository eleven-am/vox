use std::{sync::Arc, time::Duration};

use serde_json::json;
use tokio::{
    sync::mpsc,
    task::JoinSet,
    time::{timeout, Instant},
};
use tonic::Status;
use webrtc::{
    data_channel::{DataChannel, DataChannelEvent},
    peer_connection::RTCIceCandidateInit,
};

use super::{
    echo::EchoCancellerSession,
    media::{self, Playout},
    peer::{Peer, PeerEvent},
    protocol::{self, ApplicationEvent},
    registry::Attachment,
    ControlCommand, ControlEvent, Rtc,
};
use crate::{
    conversation,
    grpc::wire::{
        self, converse_client_message::Msg as Command, converse_server_message::Msg as Event,
    },
};

const IO_TIMEOUT: Duration = Duration::from_secs(2);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const BROWSER_MESSAGE_BYTES: usize = 64 * 1024;
const MAX_PENDING_CANDIDATES: usize = 256;
const MAX_QUEUED_BROWSER_EVENTS: usize = 128;
const MAX_QUEUED_BROWSER_BYTES: usize = 256 * 1024;

pub(super) async fn run(
    rtc: Arc<Rtc>,
    id: String,
    attachment: Attachment,
    mut commands: mpsc::Receiver<ControlCommand>,
    output: mpsc::Sender<ControlEvent>,
) {
    let Attachment {
        permit: _permit,
        browser_events,
        media,
    } = attachment;
    let mut session = Session::new(rtc, id, output, browser_events, media);
    let close_reason = match session.drive(&mut commands).await {
        Ok(reason) => reason,
        Err(status) => {
            let generation = session.generation();
            let _ = session
                .publish(ControlEvent::error(status, false, generation))
                .await;
            "session_failed".into()
        }
    };
    session.media_tasks.abort_all();
    session.conversation_task.abort_all();
    if let Some(peer) = session.peer.take() {
        let _ = timeout(IO_TIMEOUT, peer.close()).await;
    }
    let _ = session.publish(ControlEvent::Closed(close_reason)).await;
}

struct Session {
    rtc: Arc<Rtc>,
    id: String,
    output: mpsc::Sender<ControlEvent>,
    browser_events: bool,
    speech_context: bool,
    word_timestamps: bool,
    media: bool,
    peer: Option<Peer>,
    connected: bool,
    connect_until: Instant,
    remote_candidates: Vec<(Option<u64>, Option<RTCIceCandidateInit>)>,
    callbacks: mpsc::Receiver<PeerEvent>,
    data: Option<Arc<dyn DataChannel>>,
    data_open: bool,
    pending_browser: std::collections::VecDeque<String>,
    pending_browser_bytes: usize,
    browser_messages: mpsc::Receiver<BrowserChannelEvent>,
    browser_message: mpsc::Sender<BrowserChannelEvent>,
    playout: Arc<Playout>,
    echo: Option<Arc<EchoCancellerSession>>,
    microphone: bool,
    media_tasks: JoinSet<Result<(), Status>>,
    rec: mpsc::Receiver<Command>,
    record: mpsc::Sender<Command>,
    conversation_input: Option<mpsc::Sender<Option<Command>>>,
    conversation_output: mpsc::Receiver<Event>,
    conversation_task: JoinSet<Result<(), conversation::Error>>,
}

impl Session {
    fn new(
        rtc: Arc<Rtc>,
        id: String,
        output: mpsc::Sender<ControlEvent>,
        browser_events: bool,
        media: bool,
    ) -> Self {
        let (_, callbacks) = mpsc::channel(1);
        let (browser_message, browser_messages) = mpsc::channel(16);
        let (record, rec) = mpsc::channel(16);
        Self {
            rtc,
            id,
            output,
            browser_events,
            speech_context: false,
            word_timestamps: false,
            media,
            peer: None,
            connected: false,
            connect_until: Instant::now() + CONNECT_TIMEOUT,
            remote_candidates: Vec::new(),
            callbacks,
            data: None,
            data_open: false,
            pending_browser: Default::default(),
            pending_browser_bytes: 0,
            browser_messages,
            browser_message,
            playout: Arc::new(Playout::default()),
            echo: None,
            microphone: false,
            media_tasks: JoinSet::new(),
            record,
            rec,
            conversation_input: None,
            conversation_output: mpsc::channel(1).1,
            conversation_task: JoinSet::new(),
        }
    }

    async fn drive(
        &mut self,
        commands: &mut mpsc::Receiver<ControlCommand>,
    ) -> Result<String, Status> {
        if self.media {
            self.publish(ControlEvent::Attached).await?;
        }
        let mut pending = None;
        let mut browser_writable = tokio::time::interval(Duration::from_millis(20));
        browser_writable.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            let input = self.conversation_input.clone();
            tokio::select! {
                _ = self.output.closed() => return Ok("transport_closed".into()),
                _ = tokio::time::sleep_until(self.connect_until),
                    if (self.media && self.peer.is_some() && !self.connected)
                        || (!self.media && self.conversation_input.is_none()) => {
                    return Err(Status::deadline_exceeded("RTC connection timed out"));
                },
                command = commands.recv(), if pending.is_none() => match command {
                    Some(ControlCommand::Close(reason)) => return Ok(if reason.is_empty() { "client_close".into() } else { reason }),
                    Some(ControlCommand::Conversation(Command::SessionUpdate(update))) if input.is_none() => self.open_conversation(update),
                    Some(ControlCommand::Conversation(Command::SessionUpdate(update))) if input.is_some() => {
                        pending = Some(Command::SessionUpdate(self.session_update(update)));
                    }
                    Some(ControlCommand::Conversation(command)) if input.is_some() => pending = Some(command),
                    Some(ControlCommand::Conversation(command)) => {
                        let generation = conversation::command_generation(&command);
                        let error = conversation::command_error("command_invalid", "Send session.update first", generation);
                        self.publish_conversation(error).await?;
                    }
                    Some(command) => {
                        let generation = command.generation().or(self.generation());
                        if let Err(error) = self.command(command).await {
                            self.publish(ControlEvent::error(error, true, generation)).await?;
                        }
                    }
                    None => return Ok("transport_closed".into()),
                },
                Some(event) = self.callbacks.recv() => {
                    if let Some(reason) = self.peer_event(event).await? {
                        self.publish(ControlEvent::Disconnected(reason.into())).await?;
                        return Ok(reason.into());
                    }
                },
                Some(message) = self.browser_messages.recv() => match message {
                    BrowserChannelEvent::Open => {
                        self.data_open = true;
                        self.flush_browser_event().await?;
                    }
                    BrowserChannelEvent::Message(event) => self.publish(ControlEvent::FromBrowser(event)).await?,
                    BrowserChannelEvent::Closed => {
                        self.publish(ControlEvent::Disconnected("data_channel_closed".into())).await?;
                        return Ok("data_channel_closed".into());
                    }
                },
                _ = browser_writable.tick(), if self.data_open && !self.pending_browser.is_empty() => {
                    self.flush_browser_event().await?;
                },
                Some(event) = self.conversation_output.recv() => self.conversation_event(event).await?,
                Some(result) = self.conversation_task.join_next(), if !self.conversation_task.is_empty() => {
                    result.map_err(|_| Status::internal("RTC conversation task failed"))??;
                    while let Ok(event) = self.conversation_output.try_recv() {
                        self.conversation_event(event).await?;
                    }
                    return Ok("conversation_closed".into());
                },
                Some(result) = self.media_tasks.join_next(), if !self.media_tasks.is_empty() => {
                    match result {
                        Err(error) if error.is_cancelled() => (),
                        Err(_) => return Err(Status::internal("RTC media task failed")),
                        Ok(result) => result?,
                    }
                },
                Some(audio) = self.rec.recv(), if pending.is_none() => {
                    if input.is_some() {
                        pending = Some(audio);
                    }
                },
                permit = reserve_conversation(input.as_ref()), if pending.is_some() => {
                    permit?.send(pending.take());
                },
            }
        }
    }

    async fn command(&mut self, command: ControlCommand) -> Result<(), Status> {
        match command {
            ControlCommand::Offer(offer) => self.offer(offer).await,
            ControlCommand::Candidate {
                candidate,
                generation,
            } => self.candidate(candidate, generation).await,
            ControlCommand::ToBrowser(event) if event.valid() => {
                self.queue_browser_event(&event)?;
                self.flush_browser_event().await
            }
            ControlCommand::ToBrowser(_) => {
                Err(Status::invalid_argument("Invalid browser event name"))
            }
            ControlCommand::Conversation(_) => {
                Err(Status::internal("RTC conversation command was not routed"))
            }
            ControlCommand::Close(_) => Err(Status::internal("RTC close was not routed")),
        }
    }

    /// Records the flags `session.configured` reports for this update and
    /// fixes the audio rate a media session's microphone track delivers.
    fn session_update(
        &mut self,
        update: wire::ConversationSessionUpdate,
    ) -> wire::ConversationSessionUpdate {
        self.speech_context = update.speech_context;
        self.word_timestamps = update.include_word_timestamps;
        if self.media {
            browser_settings(update)
        } else {
            update
        }
    }

    fn open_conversation(&mut self, update: wire::ConversationSessionUpdate) {
        let update = self.session_update(update);
        let playout = self.media.then(|| {
            let playout: Arc<dyn conversation::OutputPlayout> = self.playout.clone();
            playout
        });
        let (input, commands) = mpsc::channel(8);
        let (output, events) = mpsc::channel(8);
        self.conversation_input = Some(input);
        self.conversation_output = events;
        self.conversation_task.spawn(conversation::run(
            self.rtc.vox.clone(),
            self.rtc.smart_turn.clone(),
            update,
            commands,
            output,
            playout,
        ));
    }

    /// The negotiation generation of the current peer connection, if any.
    fn generation(&self) -> Option<u64> {
        self.peer.as_ref().and_then(|peer| peer.generation)
    }

    async fn offer(&mut self, offer: wire::RtcControlOffer) -> Result<(), Status> {
        let generation = offer.generation;
        match self.peer.as_ref() {
            None if !offer.restart => (),
            Some(peer) if offer.restart && generation.is_some() && generation > peer.generation => {
                ()
            }
            _ => {
                return Err(Status::failed_precondition(
                    "Invalid RTC negotiation generation",
                ))
            }
        }
        let description = offer
            .offer
            .ok_or_else(|| Status::invalid_argument("Missing RTC offer"))?;
        let ice = self.rtc.registry.server_ice()?;
        let (callback, callbacks) = mpsc::channel(128);
        let (peer, answer) =
            Peer::answer(description, generation, ice, self.rtc.udp, callback).await?;
        let candidates = std::mem::take(&mut self.remote_candidates);
        for (candidate_generation, candidate) in candidates {
            if candidate_generation == generation {
                if let Err(error) = peer.add_candidate(candidate).await {
                    peer.close().await;
                    return Err(error);
                }
            } else if candidate_generation > generation {
                self.remote_candidates
                    .push((candidate_generation, candidate));
            }
        }
        self.media_tasks.abort_all();
        while self.media_tasks.join_next().await.is_some() {}
        self.playout.sender_aborted();
        self.callbacks = callbacks;
        self.data = None;
        self.data_open = false;
        self.echo = Some(Arc::new(EchoCancellerSession::new()));
        self.microphone = false;
        let (record, rec) = mpsc::channel(16);
        self.record = record;
        self.rec = rec;
        let (browser_message, browser_messages) = mpsc::channel(16);
        self.browser_message = browser_message;
        self.browser_messages = browser_messages;
        self.connected = false;
        self.connect_until = Instant::now() + CONNECT_TIMEOUT;
        let previous = self.peer.replace(peer);
        let published = self
            .publish(ControlEvent::Answer { answer, generation })
            .await;
        if let Some(peer) = previous {
            let _ = timeout(IO_TIMEOUT, peer.close()).await;
        }
        published
    }

    async fn candidate(
        &mut self,
        candidate: Option<RTCIceCandidateInit>,
        generation: Option<u64>,
    ) -> Result<(), Status> {
        if candidate
            .as_ref()
            .is_some_and(|candidate| candidate.candidate.len() > 4096)
        {
            return Err(Status::invalid_argument("RTC ICE candidate is too large"));
        }
        if let Some(peer) = self.peer.as_ref() {
            if peer.generation == generation {
                return peer.add_candidate(candidate).await;
            }
            if peer.generation > generation {
                return Ok(());
            }
        }
        if self.remote_candidates.len() >= MAX_PENDING_CANDIDATES {
            return Err(Status::resource_exhausted(
                "Too many pending RTC ICE candidates",
            ));
        }
        self.remote_candidates.push((generation, candidate));
        Ok(())
    }

    async fn peer_event(&mut self, event: PeerEvent) -> Result<Option<&'static str>, Status> {
        let Some(peer) = &self.peer else {
            return Ok(None);
        };
        let generation = match &event {
            PeerEvent::Candidate { generation, .. }
            | PeerEvent::Track { generation, .. }
            | PeerEvent::Data { generation, .. }
            | PeerEvent::Connected { generation }
            | PeerEvent::State { generation, .. }
            | PeerEvent::Closed { generation, .. } => *generation,
        };
        if peer.generation != generation {
            return Ok(None);
        }
        let echo = self
            .echo
            .as_ref()
            .ok_or_else(|| Status::internal("RTC peer audio was not initialized"))?;
        match event {
            PeerEvent::Connected { .. } if !self.connected => {
                self.connected = true;
                self.media_tasks.spawn(media::send_audio(
                    self.playout.clone(),
                    peer.output(),
                    peer.ssrc,
                    peer.payload_type,
                    echo.clone(),
                ));
            }
            PeerEvent::Connected { .. } => (),
            PeerEvent::Candidate { candidate, .. } => {
                self.publish(ControlEvent::Candidate {
                    candidate,
                    generation,
                })
                .await?
            }
            PeerEvent::State { event, state, .. } => {
                self.publish(ControlEvent::PeerState {
                    event,
                    state,
                    generation,
                })
                .await?
            }
            PeerEvent::Track { track, .. } if !self.microphone => {
                self.microphone = true;
                self.media_tasks.spawn(media::receive_audio(
                    track,
                    self.record.clone(),
                    echo.clone(),
                ));
            }
            PeerEvent::Track { .. } => (),
            PeerEvent::Data { channel, .. } if self.data.is_none() => {
                self.media_tasks.spawn(receive_browser(
                    channel.clone(),
                    self.browser_message.clone(),
                ));
                self.data = Some(channel);
            }
            PeerEvent::Data { .. } => (),
            PeerEvent::Closed { reason, .. } => return Ok(Some(reason)),
        }
        Ok(None)
    }

    async fn conversation_event(&mut self, event: Event) -> Result<(), Status> {
        if let Event::SessionCreated(session) = event {
            return self
                .publish(ControlEvent::SessionConfigured {
                    session,
                    speech_context: self.speech_context,
                    word_timestamps: self.word_timestamps,
                })
                .await;
        }
        if !self.media {
            return self.publish(ControlEvent::Conversation(event)).await;
        }
        match &event {
            Event::AudioSuspend(hold) => self.playout.suspend(&hold.response_id, hold.candidate_id),
            Event::AudioResume(hold) => self.playout.resume(&hold.response_id, hold.candidate_id),
            _ => (),
        }
        match event {
            Event::AudioDelta(audio) => self.playout.enqueue(audio),
            event => self.publish_conversation(event).await,
        }
    }

    async fn publish_conversation(&self, event: Event) -> Result<(), Status> {
        if self.browser_events {
            if let Some(event) = protocol::native_event(&event, &self.id) {
                if let Some(channel) = &self.data {
                    let _ = channel.try_send_text(&json!(event).to_string()).await;
                }
            }
        }
        self.publish(ControlEvent::Conversation(event)).await
    }

    fn queue_browser_event(&mut self, event: &ApplicationEvent) -> Result<(), Status> {
        let payload = json!(event).to_string();
        if payload.len() > BROWSER_MESSAGE_BYTES {
            return Err(Status::resource_exhausted("Browser event is too large"));
        }
        if self.pending_browser.len() >= MAX_QUEUED_BROWSER_EVENTS
            || self.pending_browser_bytes + payload.len() > MAX_QUEUED_BROWSER_BYTES
        {
            return Err(Status::resource_exhausted(
                "Too many pending browser events",
            ));
        }
        self.pending_browser_bytes += payload.len();
        self.pending_browser.push_back(payload);
        Ok(())
    }

    async fn flush_browser_event(&mut self) -> Result<(), Status> {
        let Some(channel) = &self.data else {
            return Ok(());
        };
        let Some(payload) = self.pending_browser.front() else {
            return Ok(());
        };
        if self.data_open && channel.try_send_text(payload).await.is_ok() {
            self.pending_browser_bytes -= payload.len();
            self.pending_browser.pop_front();
        }
        Ok(())
    }

    async fn publish(&self, event: ControlEvent) -> Result<(), Status> {
        send(&self.output, event).await
    }
}

async fn reserve_conversation(
    input: Option<&mpsc::Sender<Option<Command>>>,
) -> Result<mpsc::Permit<'_, Option<Command>>, Status> {
    let input = input.ok_or_else(|| Status::internal("RTC conversation input unavailable"))?;
    input
        .reserve()
        .await
        .map_err(|_| Status::cancelled("RTC conversation closed"))
}

/// Sets the audio rate of the browser's microphone track, leaving model and
/// turn requests as the client sent them.
fn browser_settings(
    mut update: wire::ConversationSessionUpdate,
) -> wire::ConversationSessionUpdate {
    update.sample_rate = media::RATE;
    update
}

async fn send<T>(output: &mpsc::Sender<T>, event: T) -> Result<(), Status> {
    timeout(IO_TIMEOUT, output.send(event))
        .await
        .map_err(|_| Status::resource_exhausted("RTC session queue stalled"))?
        .map_err(|_| Status::cancelled("RTC session closed"))
}

enum BrowserChannelEvent {
    Open,
    Message(ApplicationEvent),
    Closed,
}

async fn receive_browser(
    channel: Arc<dyn DataChannel>,
    output: mpsc::Sender<BrowserChannelEvent>,
) -> Result<(), Status> {
    while let Some(event) = channel.poll().await {
        match event {
            DataChannelEvent::OnOpen => send(&output, BrowserChannelEvent::Open).await?,
            DataChannelEvent::OnMessage(message) if message.data.len() <= BROWSER_MESSAGE_BYTES => {
                if let Ok(mut event) = serde_json::from_slice::<ApplicationEvent>(&message.data) {
                    if event.valid() {
                        event.event = event.event.trim().into();
                        send(&output, BrowserChannelEvent::Message(event)).await?;
                    }
                }
            }
            DataChannelEvent::OnClose | DataChannelEvent::OnError => break,
            _ => (),
        }
    }
    send(&output, BrowserChannelEvent::Closed).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browser_bootstrap_normalizes_media_settings_without_rewriting_model_requests() {
        let update = browser_settings(wire::ConversationSessionUpdate {
            stt_model: "parakeet-stt-onnx:tdt-0.6b-v3".into(),
            tts_model: "kokoro-tts-onnx:v1.0".into(),
            turn_profile: "browser_default".into(),
            turn_detector: "livekit".into(),
            voice: "af_heart".into(),
            turn_previews: true,
            ..Default::default()
        });
        assert_eq!(update.stt_model, "parakeet-stt-onnx:tdt-0.6b-v3");
        assert_eq!(update.tts_model, "kokoro-tts-onnx:v1.0");
        assert_eq!(update.turn_detector, "livekit");
        assert_eq!(update.turn_profile, "browser_default");
        assert_eq!(update.voice, "af_heart");
        assert_eq!(update.sample_rate, media::RATE);
        assert!(update.turn_previews);
    }
}
