//! The session's conversation: opening it on the first `session.update`,
//! queueing commands to it, and receiving its events and its end.

use std::{future::pending, sync::Arc};

use tokio::{sync::mpsc, task::JoinSet};

use crate::{
    conversation::{self, Error},
    grpc::wire::{
        self, converse_client_message::Msg as Command, converse_server_message::Msg as Event,
    },
    rtc::{
        media::{self, Playout},
        ControlEvent, Rtc,
    },
};

const COMMAND_CAPACITY: usize = 8;

/// The session's conversation task, its command and event queues, and the
/// flags of the last `session.update` that `session.configured` reports.
pub(super) struct ConversationLink {
    input: Option<mpsc::Sender<Option<Command>>>,
    events: mpsc::Receiver<Event>,
    task: JoinSet<Result<(), Error>>,
    speech_context: bool,
    word_timestamps: bool,
}

/// What the conversation produced for the session loop.
pub(super) enum LinkEvent {
    /// A conversation event.
    Event(Box<Event>),
    /// The conversation ended, cleanly or with its failure.
    Ended(Result<(), Error>),
}

impl ConversationLink {
    /// A link with no conversation yet.
    pub(super) fn new() -> Self {
        Self {
            input: None,
            events: mpsc::channel(1).1,
            task: JoinSet::new(),
            speech_context: false,
            word_timestamps: false,
        }
    }

    /// Installs the bounded command queue and returns its conversation end.
    pub(super) fn open_input(&mut self) -> mpsc::Receiver<Option<Command>> {
        let (input, commands) = mpsc::channel(COMMAND_CAPACITY);
        self.input = Some(input);
        commands
    }

    /// The conversation's command queue, once it is open.
    pub(super) fn input(&self) -> Option<mpsc::Sender<Option<Command>>> {
        self.input.clone()
    }

    /// Records the flags `session.configured` reports for `update` and fixes
    /// the audio rate a media session's microphone track delivers.
    pub(super) fn update(
        &mut self,
        update: wire::ConversationSessionUpdate,
        media: bool,
    ) -> wire::ConversationSessionUpdate {
        self.speech_context = update.speech_context;
        self.word_timestamps = update.include_word_timestamps;
        if media {
            browser_settings(update)
        } else {
            update
        }
    }

    /// Starts the conversation on the session's first `session.update`; a
    /// media session gives it the RTC playout.
    pub(super) fn open(
        &mut self,
        rtc: &Rtc,
        update: wire::ConversationSessionUpdate,
        media: bool,
        playout: &Arc<Playout>,
    ) {
        let update = self.update(update, media);
        let playout = media.then(|| {
            let playout: Arc<dyn conversation::OutputPlayout> = playout.clone();
            playout
        });
        let commands = self.open_input();
        let (output, events) = mpsc::channel(8);
        self.events = events;
        self.task.spawn(conversation::run(
            rtc.vox.clone(),
            rtc.smart_turn.clone(),
            update,
            commands,
            output,
            playout,
        ));
    }

    /// The `session.configured` event for the conversation's `session.created`.
    pub(super) fn configured(&self, session: wire::ConversationSessionCreated) -> ControlEvent {
        ControlEvent::SessionConfigured {
            session,
            speech_context: self.speech_context,
            word_timestamps: self.word_timestamps,
        }
    }

    /// The next conversation event, or the conversation's end.
    pub(super) async fn next_event(&mut self) -> LinkEvent {
        tokio::select! {
            Some(event) = self.events.recv() => LinkEvent::Event(Box::new(event)),
            Some(result) = self.task.join_next(), if !self.task.is_empty() => {
                LinkEvent::Ended(
                    result
                        .map_err(|_| Error::Internal("RTC conversation task failed".into()))
                        .and_then(|ended| ended),
                )
            },
            else => pending().await,
        }
    }

    /// An event the ended conversation left queued, if any.
    pub(super) fn queued_event(&mut self) -> Option<Event> {
        self.events.try_recv().ok()
    }

    /// Stops the conversation.
    pub(super) fn abort(&mut self) {
        self.task.abort_all();
    }
}

/// Reserves room in the conversation's command queue.
pub(super) async fn reserve_conversation(
    input: Option<&mpsc::Sender<Option<Command>>>,
) -> Result<mpsc::Permit<'_, Option<Command>>, Error> {
    let input =
        input.ok_or_else(|| Error::Internal("RTC conversation input unavailable".into()))?;
    input
        .reserve()
        .await
        .map_err(|_| Error::Closed("RTC conversation closed".into()))
}

/// Sets the audio rate of the browser's microphone track, leaving model and
/// turn requests as the client sent them.
fn browser_settings(
    mut update: wire::ConversationSessionUpdate,
) -> wire::ConversationSessionUpdate {
    update.sample_rate = media::RATE;
    update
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
