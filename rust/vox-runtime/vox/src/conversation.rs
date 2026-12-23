//! Live conversations: recognition of the user's turns, synthesis of the
//! agent's replies, and interruption handling between them.
//!
//! Transports (gRPC `Converse`, PondSocket and RTC) parse client commands
//! into the protobuf command type, call [`run`], and translate its events and
//! [`Error`] for their clients.

mod audio_feed;
mod configure;
mod error;
mod events;
mod final_transcript;
mod interruption;
mod response;
mod response_commands;
mod response_lifecycle;
mod response_start;
mod session;
mod settings;
mod speech_events;
/// What the user heard of an interrupted reply.
pub(crate) mod spoken_history;
mod turn;

use std::{collections::HashSet, sync::Arc};

use tokio::sync::mpsc;
use vox_stt::{LiveFormat, LiveSession, SmartTurn};

use self::{
    audio_feed::AudioFeed,
    events::{publish, Sink},
    session::{Session, State},
    settings::Settings,
    spoken_history::Snapshot,
    turn::TurnText,
};
pub(crate) use self::{
    error::Error,
    events::{command_error, command_generation},
    settings::is_turn_detector,
};
use crate::{
    grpc::wire::{
        self, converse_client_message::Msg as Command, converse_server_message::Msg as Event,
    },
    synthesis::SessionVoice,
    Vox,
};

/// The transport's playout of reply audio, for transports that play it
/// themselves and can report what the user actually heard.
#[async_trait::async_trait]
pub(crate) trait OutputPlayout: Send + Sync {
    /// Starts tracking the playout of reply `response`.
    fn begin(&self, response: &str);
    /// Resolves once every audio packet through `through_sequence` has played.
    async fn drained(&self, response: &str, through_sequence: u32);
    /// Starts a text span whose audio follows.
    fn start_span(&self, response: &str, text: String);
    /// Ends the current span at output sample `through_sample`.
    fn size_span(&self, response: &str, through_sample: u64);
    /// Drops the reply's queued audio and returns what was played of it.
    fn clear_and_snapshot(&self, response: &str) -> Option<Snapshot>;
}

/// Runs one conversation from its first `session.update` until its client
/// closes the command stream.
///
/// A `session.update` naming an unknown model, voice, profile or detector is
/// answered with a recoverable `command_invalid` error, and the conversation
/// waits for another `session.update` before it opens recognition. Capacity
/// and engine failures end the conversation with an error.
pub(crate) async fn run(
    vox: Arc<Vox>,
    model: SmartTurn,
    update: wire::ConversationSessionUpdate,
    mut commands: mpsc::Receiver<Option<Command>>,
    output: Sink,
    playout: Option<Arc<dyn OutputPlayout>>,
) -> Result<(), Error> {
    let Some((voice, settings)) =
        configure::negotiate(&vox, update, &mut commands, &output).await?
    else {
        return Ok(());
    };
    let LiveSession { input, output: stt } = vox
        .stt
        .open_conversation(
            LiveFormat {
                sample_rate: settings.sample_rate,
                channels: 1,
            },
            model,
            settings.recognition,
        )
        .map_err(|error| match error {
            vox_stt::Error::Busy => Error::Busy(error.to_string().into()),
            _ => Error::Unavailable(error.to_string().into()),
        })?;
    let evidence = input.evidence_control();
    let mut audio = AudioFeed::new(input);
    let (tts_events, tts) = mpsc::channel(1);
    publish(&output, session_created(&vox, &voice, &settings)?).await?;
    let mut session = Session {
        vox,
        settings,
        voice,
        playout,
        output,
        evidence,
        tts_events,
        state: State::Idle,
        response: None,
        spoken: None,
        pending_transcript: None,
        generations: HashSet::new(),
        next_candidate: 0,
        turn: TurnText::default(),
        trace_interruption: std::env::var_os("VOX_LIVE_GRPC_TRACE_EVIDENCE")
            .is_some_and(|value| value == "1"),
    };
    session.drive(commands, &mut audio, stt, tts).await
}

fn session_created(vox: &Vox, voice: &SessionVoice, settings: &Settings) -> Result<Event, Error> {
    Ok(Event::SessionCreated(wire::ConversationSessionCreated {
        turn_profile: settings.turn_profile.clone(),
        policy: Some(settings.policy()),
        turn_previews: settings.recognition.turn_previews,
        turn_detector: settings::TURN_DETECTOR.into(),
        stt_model: crate::speech::PARAKEET_MODEL.into(),
        tts_model: vox
            .tts
            .session_model(voice)
            .map_err(|error| Error::Unavailable(error.to_string().into()))?,
        voice: voice.name().into(),
        language: settings.language.clone(),
        sample_rate: settings.sample_rate,
        vad_backend: settings::VAD.into(),
    }))
}
