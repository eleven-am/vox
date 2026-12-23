//! The session's conversation: opening it on the first `session.update`,
//! and routing its events to the control channel, the playout and the
//! browser's data channel.

use std::sync::Arc;

use serde_json::json;
use tokio::sync::mpsc;

use super::{super::protocol, Session};
use crate::{
    conversation::{self, Error},
    grpc::wire::{
        self, converse_client_message::Msg as Command, converse_server_message::Msg as Event,
    },
    rtc::{media, ControlEvent},
};

impl Session {
    /// Records the flags `session.configured` reports for this update and
    /// fixes the audio rate a media session's microphone track delivers.
    pub(super) fn session_update(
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

    /// Starts the session's conversation on its first `session.update`; a
    /// media session gives it the RTC playout.
    pub(super) fn open_conversation(&mut self, update: wire::ConversationSessionUpdate) {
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

    /// Routes one conversation event: `session.created` with this session's
    /// flags, reply audio to the playout of a media session, and every other
    /// event to the control channel.
    pub(super) async fn conversation_event(&mut self, event: Event) -> Result<(), Error> {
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

    /// Publishes a conversation event on the control channel, mirroring the
    /// browser-facing ones onto the data channel when enabled.
    pub(super) async fn publish_conversation(&self, event: Event) -> Result<(), Error> {
        if self.browser_events {
            if let Some(event) = protocol::native_event(&event, &self.id) {
                if let Some(channel) = &self.data {
                    let _ = channel.try_send_text(&json!(event).to_string()).await;
                }
            }
        }
        self.publish(ControlEvent::Conversation(event)).await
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
