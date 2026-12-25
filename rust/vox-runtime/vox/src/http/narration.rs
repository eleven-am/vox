//! The `/v1/audio/speech/stream` WebSocket: a client configures a voice,
//! sends its text, and receives the narration as events and audio frames.

mod encoding;
mod protocol;
mod render;

use std::time::Duration;

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Extension, State,
    },
    response::Response,
};
use tokio::{sync::mpsc, time::timeout};

use self::{
    protocol::{Command, CommandType, Event, Format, Frame},
    render::Narration,
};
use super::{
    realtime::{close_audio_stream, close_expired, send_json, send_message},
    App,
};
use crate::{
    access::{Expired, Principal},
    speech::{self, Error},
};

const MAX_FRAME: usize = 64 * 1024;
const MAX_TEXT: usize = 1024 * 1024;
const CONFIG_TIMEOUT: Duration = Duration::from_secs(5);
const INPUT_TIMEOUT: Duration = Duration::from_secs(300);
const OUTPUT_TIMEOUT: Duration = Duration::from_secs(30);
const OUTPUT_RATE: u32 = 24_000;

/// Upgrades to the narration WebSocket. A failure is reported as an
/// `error` event before the socket closes.
pub(super) async fn upgrade(
    State(app): State<App>,
    Extension(principal): Extension<Principal>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.max_message_size(MAX_FRAME)
        .max_frame_size(MAX_FRAME)
        .on_upgrade(move |mut ws| async move {
            match principal.deadline.limit(run(&mut ws, &app)).await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    let _ = send_json(
                        &mut ws,
                        Event::Error {
                            message: error.message().into(),
                        },
                    )
                    .await;
                }
                Err(Expired) => return close_expired(&mut ws).await,
            }
            close_audio_stream(&mut ws).await;
        })
}

async fn run(ws: &mut WebSocket, app: &App) -> Result<(), Error> {
    let Some(Ok(Message::Text(config))) = timeout(CONFIG_TIMEOUT, ws.recv())
        .await
        .map_err(|_| Error::Invalid("Send stream config first"))?
    else {
        return Err(Error::Invalid("Send stream config first"));
    };
    let Ok(Command::Config(config)) = serde_json::from_str(&config) else {
        return Err(Error::Invalid("Invalid stream config"));
    };
    let generation = crate::synthesis::generation_params(config.params.unwrap_or_default())
        .map_err(speech::Error::from)?;
    let _slot = app
        .speech_responses
        .try_acquire()
        .map_err(|_| Error::Busy)?;
    let format = Format::parse(config.response_format.as_deref())?;
    let speed = speech::synthesis_speed(config.speed.unwrap_or_default());
    let voice = app
        .vox
        .narration_voice(
            config.model.as_deref().unwrap_or_default(),
            config.voice.as_deref().unwrap_or_default(),
            config.language.as_deref().unwrap_or_default(),
            speed,
            generation,
        )
        .await?;
    let chunk_chars = match config.chunk_chars {
        Some(limit) => limit.count()?.unwrap_or(voice.chunk_chars),
        None => voice.chunk_chars,
    };
    send_json(
        ws,
        Event::Ready {
            model: voice.model.clone(),
            voice: config.voice,
            response_format: format,
            chunk_chars,
        },
    )
    .await?;
    let Some(text) = timeout(INPUT_TIMEOUT, collect_text(ws))
        .await
        .map_err(|_| Error::Invalid("Speech input timed out"))??
    else {
        return Ok(());
    };
    if text.trim().is_empty() {
        return Err(Error::Invalid("Speech input must be nonempty"));
    }
    let (frames, receiver) = mpsc::channel(8);
    let request = Narration {
        voice,
        format,
        text: &text,
        chunk_chars,
    };
    tokio::try_join!(request.render(frames), play(ws, receiver))?;
    Ok(())
}

async fn collect_text(ws: &mut WebSocket) -> Result<Option<String>, Error> {
    let mut collected = String::new();
    loop {
        match ws.recv().await {
            Some(Ok(Message::Text(frame))) => match serde_json::from_str::<Command>(&frame) {
                Ok(Command::End) => return Ok(Some(collected)),
                Ok(Command::Text { text }) => {
                    if collected.len().saturating_add(text.len()) > MAX_TEXT {
                        return Err(Error::Invalid("Speech input exceeds its byte limit"));
                    }
                    collected.push_str(&text);
                }
                result => send_json(ws, command_error(&frame, result.err())).await?,
            },
            Some(Ok(Message::Binary(_))) => {
                send_json(
                    ws,
                    Event::Error {
                        message: "Binary messages are not supported for TTS input".into(),
                    },
                )
                .await?
            }
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => (),
            _ => return Ok(None),
        }
    }
}

fn command_error(frame: &str, error: Option<serde_json::Error>) -> Event {
    let message = match serde_json::from_str::<CommandType>(frame) {
        Ok(command) => format!("Unsupported speech stream command: {}", command.name),
        Err(_) => error.map_or_else(
            || "Invalid speech stream command".into(),
            |error| error.to_string(),
        ),
    };
    Event::Error {
        message: message.into(),
    }
}

async fn play(ws: &mut WebSocket, mut frames: mpsc::Receiver<Frame>) -> Result<(), Error> {
    loop {
        tokio::select! {
            input = ws.recv() => match input {
                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => return Err(Error::Unavailable),
                _ => (),
            },
            frame = frames.recv() => match frame {
                Some(Frame::Event(event)) => send_json(ws, event).await?,
                Some(Frame::Audio(bytes)) => send_message(ws, Message::Binary(bytes)).await?,
                None => return Ok(()),
            },
        }
    }
}
