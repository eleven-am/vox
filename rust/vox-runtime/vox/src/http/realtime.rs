use std::{sync::Arc, time::Duration};

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    response::Response,
};
use tokio::{sync::mpsc, time::timeout};

use super::App;
use crate::{speech, streaming, Vox};

const MAX_FRAME: usize = 512 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(5);

pub(super) async fn upgrade(State(app): State<App>, ws: WebSocketUpgrade) -> Response {
    ws.max_message_size(MAX_FRAME)
        .max_frame_size(MAX_FRAME)
        .on_upgrade(move |mut ws| async move {
            if let Err(error) = run(&mut ws, app.vox).await {
                let _ = send(
                    &mut ws,
                    streaming::Event::Error {
                        message: error.message(),
                    },
                )
                .await;
            }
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
    let (mut input, mut output) = config.open(&vox)?;
    send(ws, streaming::Event::Ready).await?;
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
                frame = ws.recv(), if frames.is_some() && pending.is_none() => match frame {
                    Some(Ok(Message::Binary(data))) => {
                        pending = Some(data);
                    }
                    Some(Ok(Message::Text(text))) => match serde_json::from_str::<ClientCommand>(&text) {
                        Ok(ClientCommand::End) => { frames.take(); },
                        _ => {
                            send(ws, streaming::Event::Error { message: "Invalid stream command" }).await?;
                        }
                    },
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                    _ => return Err(speech::Error::Unavailable),
                },
                event = output.next() => match event? {
                    Some(event) => send(ws, event).await?,
                    None => return send(ws, streaming::Event::Done).await,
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

async fn send(ws: &mut WebSocket, event: streaming::Event) -> Result<(), speech::Error> {
    let payload = serde_json::to_string(&event).map_err(|_| speech::Error::Internal)?;
    timeout(IO_TIMEOUT, ws.send(Message::Text(payload.into())))
        .await
        .map_err(|_| speech::Error::Unavailable)?
        .map_err(|_| speech::Error::Unavailable)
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
            if settings.sample_rate == 48_000 && settings._language == "en" && !settings.partials));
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
