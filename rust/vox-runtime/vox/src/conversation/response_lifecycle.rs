//! The active reply's output: its audio, its completion, and its end when it
//! fails or is cancelled, with the spoken-text history that follows.

use tokio::time::Instant;

use super::{
    error::Error,
    response::{Identity, Output, ResponseEvent},
    session::{Session, State},
    spoken_history::Resolution,
};
use crate::grpc::wire::{self, converse_server_message::Msg as Event};

impl Session {
    /// Applies one synthesis event of the active reply; events of an earlier
    /// reply are ignored.
    pub(super) async fn audio(&mut self, event: ResponseEvent) -> Result<(), Error> {
        let Some(response) = self
            .response
            .as_mut()
            .filter(|response| response.id == event.id)
        else {
            return Ok(());
        };
        match event.output {
            Output::SpanStarted(text) => {
                if let Some(playout) = &self.playout {
                    playout.start_span(&response.id.response, text);
                }
                Ok(())
            }
            Output::Audio(pcm) => match response.encode_audio(pcm) {
                Ok(Some(audio)) => self.emit_audio(audio).await,
                Ok(None) => Ok(()),
                Err(error) => self.fail_response(error).await,
            },
            Output::SpanSized(through_sample) => {
                if let Some(playout) = &self.playout {
                    playout.size_span(
                        &response.id.response,
                        response.playout_boundary(through_sample),
                    );
                }
                Ok(())
            }
            Output::Done => {
                let tail = match response.flush_audio() {
                    Ok(tail) => tail,
                    Err(error) => return self.fail_response(error).await,
                };
                response.synthesis_done = true;
                if let Some(tail) = tail {
                    self.emit_audio(tail).await?;
                }
                Ok(())
            }
            Output::Failed(error) => self.fail_response(&error).await,
        }
    }

    async fn emit_audio(&mut self, audio: wire::ConversationAudioDelta) -> Result<(), Error> {
        let samples = audio.audio.len() / std::mem::size_of::<i16>();
        self.transition(State::Speaking).await?;
        self.emit(Event::AudioDelta(audio)).await?;
        if let Some(response) = &mut self.response {
            response.audio_sent(samples, Instant::now());
        }
        Ok(())
    }

    /// Ends a reply whose audio has all been sent and played.
    pub(super) async fn finish_response(&mut self) -> Result<(), Error> {
        let Some(mut response) = self.response.take() else {
            return Ok(());
        };
        self.evidence.request(None);
        if response.candidate.is_some() {
            if let Some(reference) = response.take_echo_reference() {
                self.turn.retired_reply = Some(reference);
            }
        }
        let id = response.id.clone();
        if let Some(playout) = &self.playout {
            playout.clear_and_snapshot(&id.response);
        }
        self.transition(self.turn.idle_state()).await?;
        self.emit(Event::ResponseDone(wire::ConversationResponseDone {
            response_id: id.response,
            generation_id: id.generation,
        }))
        .await
    }

    async fn fail_response(&mut self, message: &str) -> Result<(), Error> {
        let generation = self
            .response
            .as_ref()
            .map(|response| response.id.generation.clone())
            .unwrap_or_default();
        self.terminate("response_failed", "").await?;
        self.transition(self.turn.idle_state()).await?;
        self.error("response_failed", message, &generation).await
    }

    /// Stops the active reply for `reason`, clearing its audio, and resolves
    /// what the user heard of it. `replacement` names a superseding generation.
    pub(super) async fn terminate(&mut self, reason: &str, replacement: &str) -> Result<(), Error> {
        let Some(response) = self.response.take() else {
            return Ok(());
        };
        let id = response.id.clone();
        let snapshot = self
            .playout
            .as_ref()
            .and_then(|playout| playout.clear_and_snapshot(&id.response));
        drop(response);
        self.evidence.request(None);
        for event in cancellation_events(&id, reason, replacement) {
            self.emit(event).await?;
        }
        self.flush_spoken_history().await?;
        match Resolution::start(id, snapshot, self.vox.stt.clone()) {
            Resolution::Ready(spoken) => self.emit(Event::ResponseSpokenText(spoken)).await?,
            Resolution::Pending(pending) => self.spoken = Some(pending),
        }
        Ok(())
    }

    /// Publishes a pending spoken-text resolution without waiting for it.
    pub(super) async fn flush_spoken_history(&mut self) -> Result<(), Error> {
        if let Some(pending) = self.spoken.take() {
            self.emit(Event::ResponseSpokenText(pending.without_waiting()))
                .await?;
        }
        Ok(())
    }
}

fn cancellation_events(id: &Identity, reason: &str, replacement: &str) -> [Event; 2] {
    [
        Event::AudioClear(wire::ConversationAudioClear {
            response_id: id.response.clone(),
            generation_id: id.generation.clone(),
            reason: reason.into(),
            superseded_by_generation_id: replacement.into(),
        }),
        Event::ResponseCancelled(wire::ConversationResponseCancelled {
            response_id: id.response.clone(),
            generation_id: id.generation.clone(),
            reason: reason.into(),
            superseded_by_generation_id: replacement.into(),
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::spoken_history;

    #[test]
    fn supersede_clears_old_generation_before_cancellation_and_does_not_invent_playout() {
        let old = Identity {
            response: "r1".into(),
            generation: "g1".into(),
        };
        let [Event::AudioClear(clear), Event::ResponseCancelled(cancelled)] =
            cancellation_events(&old, "superseded", "g2")
        else {
            panic!("wrong cancellation sequence");
        };
        assert_eq!(clear.generation_id, "g1");
        assert_eq!(clear.superseded_by_generation_id, "g2");
        assert_eq!(cancelled.response_id, clear.response_id);
        assert_eq!(cancelled.reason, "superseded");
        let spoken = spoken_history::unavailable(old);
        assert_eq!(spoken.response_id, clear.response_id);
        assert_eq!(spoken.partial_status, "playout_unavailable");
        assert!(spoken.spoken_text.is_empty());
    }
}
