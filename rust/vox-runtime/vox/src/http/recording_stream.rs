//! The `/v1/audio/transcriptions/stream` WebSocket: a client configures a
//! recording stream, uploads audio frames, and receives progress and the
//! final transcript.

mod protocol;

use std::time::Duration;

use axum::{
    body::Bytes,
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Extension, State,
    },
    response::Response,
};
use tokio::{sync::mpsc, time::timeout};
use vox_stt::{RecordingOptions, RecordingStream};

use self::protocol::{Command, Config, Done, Event};
use super::{
    realtime::{close_audio_stream, close_expired, send_json},
    App,
};
use crate::{
    access::{Expired, Principal},
    speech::{sample_milliseconds, timestamps::Segment, Error, TranscriptParts, PARAKEET_MODEL},
    Vox,
};

const CONFIG_LIMIT: Duration = Duration::from_secs(5);
const IDLE_LIMIT: Duration = Duration::from_secs(30);

/// Upgrades to the recording stream WebSocket. A failure is reported as an
/// `error` event before the socket closes.
pub(super) async fn upgrade(
    State(app): State<App>,
    Extension(principal): Extension<Principal>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.max_message_size(vox_stt::MAX_RECORDING_STREAM_FRAME_BYTES)
        .max_frame_size(vox_stt::MAX_RECORDING_STREAM_FRAME_BYTES)
        .on_upgrade(move |mut ws| async move {
            match principal.deadline.limit(run(&mut ws, &app)).await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    let _ = send_json(
                        &mut ws,
                        Event::Error {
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

async fn run(ws: &mut WebSocket, app: &App) -> Result<(), Error> {
    let Some(Ok(Message::Text(config))) = timeout(CONFIG_LIMIT, ws.recv())
        .await
        .map_err(|_| Error::Invalid("Send stream config first"))?
    else {
        return Err(Error::Invalid("Send stream config first"));
    };
    let Ok(Command::Config(mut config)) = serde_json::from_str(&config) else {
        return Err(Error::Invalid("Invalid stream config"));
    };
    let vox = &app.vox;
    vox.validate_recognition(
        config.model.as_deref().unwrap_or_default(),
        config.temperature.unwrap_or_default(),
    )?;
    let (format, ready) = config.normalize()?;
    let stream = vox.stt.open_recording_stream(
        format,
        ready.chunk_ms,
        ready.overlap_ms,
        app.uploads.byte_limit() as u64,
        RecordingOptions {
            capture_context: config.speech_context && vox.speech_context.is_some(),
            word_timestamps: config.word_timestamps,
            format: None,
        },
    )?;
    send_json(ws, Event::Ready(ready)).await?;
    let (audio, frames) = mpsc::channel(1);
    let (results, events) = mpsc::channel(2);
    tokio::try_join!(
        process(vox, config, stream, frames, results),
        exchange(ws, audio, events)
    )?;
    Ok(())
}

async fn exchange(
    ws: &mut WebSocket,
    audio: mpsc::Sender<Bytes>,
    mut events: mpsc::Receiver<Event>,
) -> Result<(), Error> {
    let mut audio = Some(audio);
    let mut pending = None;
    loop {
        tokio::select! {
            permit = reserve(audio.clone()), if pending.is_some() => {
                permit?.send(pending.take().unwrap());
            },
            incoming = ws.recv(), if pending.is_none() => match incoming {
                Some(Ok(Message::Binary(data))) if audio.is_some() => pending = Some(data),
                Some(Ok(Message::Text(text))) if audio.is_some() => {
                    if matches!(serde_json::from_str::<Command>(&text), Ok(Command::End)) {
                        audio.take();
                    } else {
                        send_json(ws, Event::Error { message: "Invalid stream command" }).await?;
                    }
                },
                Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Binary(_) | Message::Text(_))) => (),
                _ => return Err(Error::Unavailable),
            },
            event = events.recv() => match event {
                Some(event) => {
                    let done = matches!(event, Event::Done(_));
                    send_json(ws, event).await?;
                    if done { return Ok(()); }
                },
                None => return Err(Error::Unavailable),
            },
        }
    }
}

async fn reserve(audio: Option<mpsc::Sender<Bytes>>) -> Result<mpsc::OwnedPermit<Bytes>, Error> {
    audio
        .ok_or(Error::Internal)?
        .reserve_owned()
        .await
        .map_err(|_| Error::Unavailable)
}

async fn process(
    vox: &Vox,
    config: Config,
    mut stream: RecordingStream,
    mut frames: mpsc::Receiver<Bytes>,
    events: mpsc::Sender<Event>,
) -> Result<(), Error> {
    let mut parts = TranscriptParts::new(true, config.word_timestamps);
    while let Some(data) = timeout(IDLE_LIMIT, frames.recv())
        .await
        .map_err(|_| Error::Invalid("Recording stream input timed out"))?
    {
        let result = stream.submit(&data, |segment| parts.push(segment)).await;
        if let Some(progress) = parts.check(result)? {
            events
                .send(Event::from(progress))
                .await
                .map_err(|_| Error::Unavailable)?;
        }
    }
    let result = stream.finish(|segment| parts.push(segment)).await;
    let (summary, processing) = parts.check(result)?;
    let mut transcript = vox
        .finish_recording(
            parts,
            summary,
            config.language,
            config.speech_context,
            processing,
        )
        .await;
    let speech_context = transcript.take_speech_context_json();
    events
        .send(Event::Done(Done {
            model: PARAKEET_MODEL,
            text: transcript.text,
            language: transcript.language,
            duration_ms: sample_milliseconds(transcript.duration_samples),
            processing_ms: transcript.processing_ms,
            segments: transcript
                .segments
                .into_iter()
                .map(|segment| Segment::from_samples(segment, 0))
                .collect(),
            speech_context,
        }))
        .await
        .map_err(|_| Error::Unavailable)
}
