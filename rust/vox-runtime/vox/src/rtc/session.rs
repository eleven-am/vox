//! One RTC or PondSocket PCM session: its peer connection, data channel,
//! conversation and the control events it reports.

mod browser;
mod conversation_link;
mod negotiation;

use std::{sync::Arc, time::Duration};

use tokio::{
    sync::mpsc,
    task::JoinSet,
    time::{timeout, Instant},
};
use webrtc::{data_channel::DataChannel, peer_connection::RTCIceCandidateInit};

use self::{browser::BrowserChannelEvent, conversation_link::reserve_conversation};
use super::{
    echo::EchoCancellerSession,
    media::Playout,
    peer::{Peer, PeerEvent},
    registry::Attachment,
    ControlCommand, ControlEvent, Rtc,
};
use crate::{
    conversation::{self, Error},
    grpc::wire::{converse_client_message::Msg as Command, converse_server_message::Msg as Event},
};

const IO_TIMEOUT: Duration = Duration::from_secs(2);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Runs one attached session until the client closes it, its peer or
/// conversation ends, or it fails, then reports `rtc.session.closed`.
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
    media_tasks: JoinSet<Result<(), Error>>,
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
    ) -> Result<String, Error> {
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
                    return Err(Error::Deadline("RTC connection timed out".into()));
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
                    result.map_err(|_| Error::Internal("RTC conversation task failed".into()))??;
                    while let Ok(event) = self.conversation_output.try_recv() {
                        self.conversation_event(event).await?;
                    }
                    return Ok("conversation_closed".into());
                },
                Some(result) = self.media_tasks.join_next(), if !self.media_tasks.is_empty() => {
                    match result {
                        Err(error) if error.is_cancelled() => (),
                        Err(_) => return Err(Error::Internal("RTC media task failed".into())),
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

    async fn command(&mut self, command: ControlCommand) -> Result<(), Error> {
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
                Err(Error::Invalid("Invalid browser event name".into()))
            }
            ControlCommand::Conversation(_) => Err(Error::Internal(
                "RTC conversation command was not routed".into(),
            )),
            ControlCommand::Close(_) => Err(Error::Internal("RTC close was not routed".into())),
        }
    }

    /// The negotiation generation of the current peer connection, if any.
    fn generation(&self) -> Option<u64> {
        self.peer.as_ref().and_then(|peer| peer.generation)
    }

    async fn publish(&self, event: ControlEvent) -> Result<(), Error> {
        send(&self.output, event).await
    }
}

/// Sends `event` on a session queue, failing when it stalls for two seconds
/// or closes.
async fn send<T>(output: &mpsc::Sender<T>, event: T) -> Result<(), Error> {
    timeout(IO_TIMEOUT, output.send(event))
        .await
        .map_err(|_| Error::Busy("RTC session queue stalled".into()))?
        .map_err(|_| Error::Closed("RTC session closed".into()))
}
