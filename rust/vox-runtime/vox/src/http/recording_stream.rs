use std::time::Duration;

use axum::{
    body::Bytes,
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    response::Response,
};
use serde::{Deserialize, Serialize};
use tokio::{sync::mpsc, time::timeout};
use vox_stt::{
    RecordingFormat, RecordingOptions, RecordingProgress, RecordingStream, RecordingStreamFormat,
};

use super::{
    realtime::{close_audio_stream, send_json},
    App,
};
use crate::{
    speech::{
        self, sample_milliseconds, timestamps::Segment, Error, TranscriptParts, PARAKEET_MODEL,
    },
    Vox,
};

const CONFIG_LIMIT: Duration = Duration::from_secs(5);
const IDLE_LIMIT: Duration = Duration::from_secs(30);

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Command {
    Config(Config),
    End,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Config {
    model: Option<String>,
    language: Option<String>,
    sample_rate: Option<u32>,
    input_format: Option<String>,
    chunk_ms: Option<Number>,
    overlap_ms: Option<Number>,
    temperature: Option<f32>,
    word_timestamps: bool,
    speech_context: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Number {
    Int(i64),
    Str(String),
}

fn bounded(value: Option<Number>, default: u32, min: u32, max: u32) -> Result<u32, Error> {
    let value = match value {
        Some(Number::Int(value)) => value,
        Some(Number::Str(text)) if !text.is_empty() => text
            .trim()
            .parse::<i64>()
            .map_err(|_| Error::Invalid("Expected integer chunk and overlap durations"))?,
        _ => return Ok(default),
    };
    Ok(value.clamp(i64::from(min), i64::from(max)) as u32)
}

#[derive(Serialize)]
struct Ready {
    model: &'static str,
    sample_rate: u32,
    input_format: String,
    chunk_ms: u32,
    overlap_ms: u32,
}

impl Config {
    fn normalize(&mut self) -> Result<(RecordingStreamFormat, Ready), Error> {
        let rate = self
            .sample_rate
            .filter(|rate| *rate != 0)
            .unwrap_or(vox_stt::SAMPLE_RATE);
        let name = self
            .input_format
            .take()
            .filter(|name| !name.is_empty())
            .map_or_else(|| "pcm16".into(), |name| name.to_ascii_lowercase());
        let format = match name.as_str() {
            "pcm16" => RecordingStreamFormat::Pcm16(rate),
            "wav" | "flac" | "mp3" | "ogg" | "webm" => RecordingStreamFormat::Encoded(
                RecordingFormat::from_hint(&name).ok_or(Error::Internal)?,
            ),
            _ => return Err(Error::Invalid("Unsupported transcription stream format")),
        };
        let chunk_ms = bounded(self.chunk_ms.take(), 30_000, 1_000, 120_000)?;
        let overlap_ms = bounded(self.overlap_ms.take(), 1_000, 0, 10_000)?;
        if overlap_ms >= chunk_ms {
            return Err(Error::Invalid("overlap_ms must be smaller than chunk_ms"));
        }
        Ok((
            format,
            Ready {
                model: PARAKEET_MODEL,
                sample_rate: rate,
                input_format: name,
                chunk_ms,
                overlap_ms,
            },
        ))
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Event {
    Ready(Ready),
    Progress {
        uploaded_ms: i32,
        processed_ms: i32,
        chunks_completed: u64,
    },
    Done(Done),
    Error {
        message: &'static str,
    },
}

impl From<RecordingProgress> for Event {
    fn from(progress: RecordingProgress) -> Self {
        Self::Progress {
            uploaded_ms: sample_milliseconds(progress.uploaded_samples),
            processed_ms: sample_milliseconds(progress.processed_samples),
            chunks_completed: progress.chunks_completed,
        }
    }
}

#[derive(Serialize)]
struct Done {
    model: &'static str,
    text: String,
    language: Option<String>,
    duration_ms: i32,
    processing_ms: i32,
    segments: Vec<Segment>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speech_context: Option<serde_json::Value>,
}

pub(super) async fn upgrade(State(app): State<App>, ws: WebSocketUpgrade) -> Response {
    ws.max_message_size(vox_stt::MAX_RECORDING_STREAM_FRAME_BYTES)
        .max_frame_size(vox_stt::MAX_RECORDING_STREAM_FRAME_BYTES)
        .on_upgrade(move |mut ws| async move {
            if let Err(error) = run(&mut ws, &app).await {
                let _ = send_json(
                    &mut ws,
                    Event::Error {
                        message: error.message(),
                    },
                )
                .await;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_matches_python_defaults_and_explicit_overlap_rules() {
        let Command::Config(mut config) = serde_json::from_str(
            r#"{"type":"config","input_format":"WebM","chunk_ms":"1000","overlap_ms":-2}"#,
        )
        .unwrap() else {
            panic!("expected a recording config");
        };
        let (_, ready) = config.normalize().unwrap();
        assert_eq!(
            serde_json::to_value(Event::Ready(ready)).unwrap(),
            serde_json::json!({
                "type":"ready", "model":PARAKEET_MODEL, "sample_rate":16000,
                "input_format":"webm", "chunk_ms":1000, "overlap_ms":0
            })
        );
        let mut invalid = Config {
            chunk_ms: Some(Number::Int(1000)),
            ..Default::default()
        };
        assert!(invalid.normalize().is_err());
    }
}
