//! The live transcription WebSocket at `/v1/audio/stream`.

use std::{sync::Arc, time::Duration};

use axum::{
    extract::{
        ws::{close_code, CloseFrame, Message, WebSocket, WebSocketUpgrade},
        Extension, State,
    },
    response::Response,
};
use tokio::{sync::mpsc, time::timeout};

use super::App;
use crate::{
    access::{Expired, Principal},
    speech, streaming, Vox,
};

const MAX_FRAME: usize = 512 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const CREDENTIAL_EXPIRED: u16 = 4401;

/// Upgrades `/v1/audio/stream` to a WebSocket that transcribes live audio,
/// sending an `error` event before closing when the session fails.
pub(super) async fn upgrade(
    State(app): State<App>,
    Extension(principal): Extension<Principal>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.max_message_size(MAX_FRAME)
        .max_frame_size(MAX_FRAME)
        .on_upgrade(move |mut ws| async move {
            match principal.deadline.limit(run(&mut ws, app.vox)).await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    let _ = send_json(
                        &mut ws,
                        streaming::Event::Error {
                            message: error.message(),
                        },
                    )
                    .await;
                }
                Err(Expired) => return close_expired(&mut ws).await,
            }
            close_audio_stream(&mut ws).await;
        })
}

async fn run(ws: &mut WebSocket, vox: Arc<Vox>) -> Result<(), speech::Error> {
    let msg = timeout(IO_TIMEOUT, ws.recv())
        .await
        .map_err(|_| speech::Error::Invalid("Missing stream config"))?;
    let Some(Ok(Message::Text(config))) = msg else {
        return Err(speech::Error::Invalid("Send stream config first"));
    };
    let frame: ClientCommand = serde_json::from_str(&config)
        .map_err(|_| speech::Error::Invalid("Invalid stream config"))?;
    let ClientCommand::Config(config) = frame else {
        return Err(speech::Error::Invalid("Send stream config first"));
    };
    let rate = config.pcm_rate();
    let (mut input, mut output) = config.open(&vox)?;
    send_json(ws, streaming::Event::Ready).await?;
    let (frames, mut packets) = mpsc::channel::<axum::body::Bytes>(2);
    let feed = async {
        while let Some(pcm) = packets.recv().await {
            input.pcm(&pcm, 0).await?;
        }
        input.finish().await
    };
    let drive = async {
        let mut frames = Some(frames);
        let mut pending = None;
        loop {
            let sender = frames.clone();
            let reserve = async move {
                match sender {
                    Some(frames) => frames
                        .reserve_owned()
                        .await
                        .map_err(|_| speech::Error::Unavailable),
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                permit = reserve, if pending.is_some() => {
                    permit?.send(pending.take().unwrap());
                },
                frame = ws.recv(), if pending.is_none() => match frame {
                    Some(Ok(Message::Binary(data))) if frames.is_some() => {
                        match streaming::validate_pcm_frame(rate, 0, data.len()) {
                            Ok(_) if !data.is_empty() => pending = Some(data),
                            Ok(_) => (),
                            Err(error) => {
                                send_json(ws, streaming::Event::Error { message: error.message() }).await?;
                            }
                        }
                    }
                    Some(Ok(Message::Text(text))) if frames.is_some() => match serde_json::from_str::<ClientCommand>(&text) {
                        Ok(ClientCommand::End) => { frames.take(); },
                        _ => {
                            send_json(ws, streaming::Event::Error { message: "Invalid stream command" }).await?;
                        }
                    },
                    Some(Ok(Message::Text(_) | Message::Binary(_))) => {}
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                    _ => return Err(speech::Error::Unavailable),
                },
                event = output.next() => match event? {
                    Some(event) => send_json(ws, event).await?,
                    None => return send_json(ws, streaming::Event::Done).await,
                },
            }
        }
    };
    tokio::try_join!(feed, drive)?;
    Ok(())
}

#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientCommand {
    Config(streaming::Config),
    End,
}

/// Sends `event` as a JSON text message. Fails when it cannot be serialized
/// or the client does not take it in time.
pub(super) async fn send_json(
    ws: &mut WebSocket,
    event: impl serde::Serialize,
) -> Result<(), speech::Error> {
    let payload = serde_json::to_string(&event).map_err(|_| speech::Error::Internal)?;
    send_message(ws, Message::Text(payload.into())).await
}

/// Sends `message`, failing with [`speech::Error::Unavailable`] when the
/// client does not take it in time or the socket is closed.
pub(super) async fn send_message(
    ws: &mut WebSocket,
    message: Message,
) -> Result<(), speech::Error> {
    timeout(IO_TIMEOUT, ws.send(message))
        .await
        .map_err(|_| speech::Error::Unavailable)?
        .map_err(|_| speech::Error::Unavailable)
}

/// Closes the socket normally and waits briefly for the client's close reply.
pub(super) async fn close_audio_stream(ws: &mut WebSocket) {
    close_with(ws, close_code::NORMAL, "").await;
}

/// Closes the socket with code 4401 because the caller's credential expired;
/// the client reconnects with a fresh one.
pub(super) async fn close_expired(ws: &mut WebSocket) {
    close_with(ws, CREDENTIAL_EXPIRED, "credential expired").await;
}

async fn close_with(ws: &mut WebSocket, code: u16, reason: &'static str) {
    let close = Message::Close(Some(CloseFrame {
        code,
        reason: reason.into(),
    }));
    if send_message(ws, close).await.is_ok() {
        let _ = timeout(IO_TIMEOUT, async {
            while let Some(Ok(message)) = ws.recv().await {
                if matches!(message, Message::Close(_)) {
                    break;
                }
            }
        })
        .await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, to_value};

    #[test]
    fn realtime_accepts_python_flattened_config_and_end_commands() {
        let config = serde_json::from_str::<ClientCommand>(
            r#"{"type":"config","sample_rate":48000,"language":"en","partials":false,"partial_stride_ms":700}"#,
        ).unwrap();
        assert!(matches!(config, ClientCommand::Config(settings)
            if settings.sample_rate == 48_000 && settings.language == "en" && !settings.partials));
        assert!(matches!(
            serde_json::from_str::<ClientCommand>(r#"{"type":"end"}"#).unwrap(),
            ClientCommand::End
        ));
        assert_eq!(
            to_value(streaming::Event::Ready).unwrap(),
            json!({"type":"ready"})
        );
        assert_eq!(
            to_value(streaming::Event::Done).unwrap(),
            json!({"type":"done"})
        );
        assert_eq!(
            to_value(streaming::Event::SpeechStopped { timestamp_ms: 420 }).unwrap(),
            json!({"type":"speech_stopped","timestamp_ms":420})
        );
    }
}
