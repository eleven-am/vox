//! Resolving a conversation's voice and settings from `session.update`.

use tokio::sync::mpsc;

use super::{
    error::Error,
    events::{command_error, command_generation, publish, Sink},
    settings::Settings,
};
use crate::{
    grpc::wire::{self, converse_client_message::Msg as Command},
    models::Kind,
    synthesis::SessionVoice,
    Vox,
};

/// Resolves the voice and settings of the first acceptable `session.update`.
///
/// A client-correctable failure (an unknown model, voice, profile or
/// detector) is answered with a recoverable `command_invalid` error, and the
/// next `session.update` is tried. Returns `None` when the client closes
/// first, and fails on capacity or engine errors.
pub(super) async fn negotiate(
    vox: &Vox,
    mut update: wire::ConversationSessionUpdate,
    commands: &mut mpsc::Receiver<Option<Command>>,
    output: &Sink,
) -> Result<Option<(SessionVoice, Settings)>, Error> {
    loop {
        match configure(vox, update).await {
            Ok(configured) => return Ok(Some(configured)),
            Err(error) => match recover(error, commands, output).await? {
                Some(next) => update = next,
                None => return Ok(None),
            },
        }
    }
}

/// Answers a failed configuration attempt. A client-correctable `error` is
/// reported as a recoverable `command_invalid` error and the client's next
/// `session.update` is returned, or `None` when the client closes first; any
/// other failure is returned and ends the conversation.
async fn recover(
    error: Error,
    commands: &mut mpsc::Receiver<Option<Command>>,
    output: &Sink,
) -> Result<Option<wire::ConversationSessionUpdate>, Error> {
    if !error.client_correctable() {
        return Err(error);
    }
    publish(
        output,
        command_error("command_invalid", error.message(), ""),
    )
    .await?;
    next_session_update(commands, output).await
}

async fn configure(
    vox: &Vox,
    update: wire::ConversationSessionUpdate,
) -> Result<(SessionVoice, Settings), Error> {
    vox.select_requested_model(&update.stt_model, Kind::Stt)?;
    let tts_model = vox.select_requested_model(&update.tts_model, Kind::Tts)?;
    let voice = vox
        .tts
        .session_voice(tts_model, &update.voice, &update.language)
        .await?;
    let settings = Settings::from_update(update).map_err(|reason| Error::Invalid(reason.into()))?;
    Ok((voice, settings))
}

/// Waits for the client's next `session.update`, answering every other
/// command with `command_invalid` and ignoring audio sent before the
/// conversation is configured. Returns `None` when the client closes.
async fn next_session_update(
    commands: &mut mpsc::Receiver<Option<Command>>,
    output: &Sink,
) -> Result<Option<wire::ConversationSessionUpdate>, Error> {
    while let Some(command) = commands.recv().await {
        match command {
            Some(Command::SessionUpdate(update)) => return Ok(Some(update)),
            Some(Command::AudioAppend(_)) => (),
            command => {
                let generation = command.as_ref().map_or("", command_generation);
                publish(
                    output,
                    command_error("command_invalid", "Send session.update first", generation),
                )
                .await?;
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grpc::wire::converse_server_message::Msg as Event;

    #[tokio::test]
    async fn commands_before_configuration_are_rejected_until_the_next_session_update() {
        let (commands, mut input) = mpsc::channel(8);
        let (output, mut events) = mpsc::channel(8);
        commands
            .send(Some(Command::ResponseStart(
                wire::ConversationResponseStart {
                    generation_id: "g1".into(),
                    ..Default::default()
                },
            )))
            .await
            .unwrap();
        commands
            .send(Some(Command::AudioAppend(Default::default())))
            .await
            .unwrap();
        commands
            .send(Some(Command::SessionUpdate(
                wire::ConversationSessionUpdate {
                    turn_profile: "headset".into(),
                    ..Default::default()
                },
            )))
            .await
            .unwrap();
        let update = next_session_update(&mut input, &output)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(update.turn_profile, "headset");
        let Some(Event::Error(error)) = events.recv().await else {
            panic!("expected one command error");
        };
        assert_eq!(
            (
                error.code.as_str(),
                error.generation_id.as_str(),
                error.recoverable
            ),
            ("command_invalid", "g1", true)
        );
        assert!(events.try_recv().is_err());
        drop(commands);
        assert!(next_session_update(&mut input, &output)
            .await
            .unwrap()
            .is_none());
    }

    async fn queued_update(
        voice: &str,
    ) -> (
        mpsc::Sender<Option<Command>>,
        mpsc::Receiver<Option<Command>>,
    ) {
        let (commands, input) = mpsc::channel(1);
        commands
            .send(Some(Command::SessionUpdate(
                wire::ConversationSessionUpdate {
                    voice: voice.into(),
                    ..Default::default()
                },
            )))
            .await
            .unwrap();
        (commands, input)
    }

    #[tokio::test]
    async fn tts_lifecycle_failures_end_configuration_but_invalid_requests_wait_for_an_update() {
        for failure in [
            vox_tts::Error::Closed,
            vox_tts::Error::WorkerInterrupted("restarted".into()),
        ] {
            let message = failure.to_string();
            let (_commands, mut input) = queued_update("af_heart").await;
            let (output, mut events) = mpsc::channel(1);
            let error = recover(Error::from(failure), &mut input, &output)
                .await
                .unwrap_err();
            assert!(
                matches!(error, Error::Closed(_) | Error::Unavailable(_)),
                "{error}"
            );
            assert_eq!(error.message(), message);
            assert!(events.try_recv().is_err());
            assert!(matches!(
                input.try_recv(),
                Ok(Some(Command::SessionUpdate(_)))
            ));
        }
        let failure = vox_tts::Error::Invalid("unknown voice");
        let message = failure.to_string();
        let (_commands, mut input) = queued_update("af_heart").await;
        let (output, mut events) = mpsc::channel(1);
        let next = recover(Error::from(failure), &mut input, &output)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(next.voice, "af_heart");
        let Ok(Event::Error(error)) = events.try_recv() else {
            panic!("expected one command error");
        };
        assert_eq!(
            (
                error.code.as_str(),
                error.message.as_str(),
                error.recoverable
            ),
            ("command_invalid", message.as_str(), true)
        );
        assert!(events.try_recv().is_err());
    }
}
