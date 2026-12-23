use std::{
    borrow::Cow,
    io,
    time::{Duration, Instant},
};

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
use tokio_stream::{wrappers::ReceiverStream, StreamExt};
use vox_tts::Event as SynthesisEvent;

use super::{
    output,
    realtime::{close_audio_stream, send_json, send_message},
    App,
};
use crate::{
    speech::{self, Error},
    synthesis::NarrationVoice,
};

const MAX_FRAME: usize = 64 * 1024;
const MAX_TEXT: usize = 1024 * 1024;
const CONFIG_TIMEOUT: Duration = Duration::from_secs(5);
const INPUT_TIMEOUT: Duration = Duration::from_secs(300);
const OUTPUT_TIMEOUT: Duration = Duration::from_secs(30);
const OUTPUT_RATE: u32 = 24_000;
const OPUS_FRAME_SAMPLES: usize = OUTPUT_RATE as usize / 50;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Command {
    Config(Config),
    Text { text: String },
    End,
}

#[derive(Deserialize)]
struct CommandType {
    #[serde(rename = "type")]
    name: String,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Config {
    model: Option<String>,
    voice: Option<String>,
    speed: Option<f32>,
    language: Option<String>,
    response_format: Option<String>,
    chunk_chars: Option<ChunkChars>,
    params: Option<serde_json::Map<String, serde_json::Value>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ChunkChars {
    Number(i64),
    Text(String),
}

impl ChunkChars {
    fn count(self) -> Result<Option<usize>, Error> {
        let value = match self {
            Self::Number(value) => value,
            Self::Text(value) if value.is_empty() => return Ok(None),
            Self::Text(value) => value
                .trim()
                .parse::<i64>()
                .map_err(|_| Error::Invalid("chunk_chars must be a non-negative integer"))?,
        };
        Ok(Some(usize::try_from(value.max(0)).unwrap_or(usize::MAX)))
    }
}

#[derive(Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Format {
    Pcm16,
    Opus,
    Mp3,
}

impl Format {
    fn parse(value: Option<&str>) -> Result<Self, Error> {
        match value.unwrap_or_default().to_ascii_lowercase().as_str() {
            "" | "pcm16" => Ok(Self::Pcm16),
            "opus" => Ok(Self::Opus),
            "mp3" => Ok(Self::Mp3),
            _ => Err(Error::Invalid(
                "Unsupported response_format; expected pcm16, opus, or mp3",
            )),
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Event {
    Ready {
        model: String,
        voice: Option<String>,
        response_format: Format,
        chunk_chars: usize,
    },
    AudioStart {
        sample_rate: u32,
        response_format: Format,
    },
    Progress {
        completed_chars: usize,
        total_chars: usize,
        chunks_completed: usize,
        chunks_total: usize,
    },
    Done {
        response_format: Format,
        audio_duration_ms: u64,
        processing_ms: u64,
        text_length: usize,
    },
    Error {
        message: Cow<'static, str>,
    },
}

enum Frame {
    Event(Event),
    Audio(Bytes),
}

pub(super) async fn upgrade(State(app): State<App>, ws: WebSocketUpgrade) -> Response {
    ws.max_message_size(MAX_FRAME)
        .max_frame_size(MAX_FRAME)
        .on_upgrade(move |mut ws| async move {
            if let Err(error) = run(&mut ws, &app).await {
                let _ = send_json(
                    &mut ws,
                    Event::Error {
                        message: error.message().into(),
                    },
                )
                .await;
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
    if config.params.is_some_and(|params| !params.is_empty()) {
        return Err(Error::Invalid(
            "Synthesis parameters are not supported by this engine",
        ));
    }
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

struct Narration<'a> {
    voice: NarrationVoice<'a>,
    format: Format,
    text: &'a str,
    chunk_chars: usize,
}

struct NarrationSize {
    chunks: usize,
    chars: usize,
}

impl Narration<'_> {
    async fn render(self, frames: mpsc::Sender<Frame>) -> Result<(), Error> {
        let format = self.format;
        let size = vox_tts::narration_chunks(self.text, self.chunk_chars).fold(
            NarrationSize {
                chunks: 0,
                chars: 0,
            },
            |size, chunk| NarrationSize {
                chunks: size.chunks + 1,
                chars: size.chars + chunk.chars().count(),
            },
        );
        let started = Instant::now();
        let total_samples = match format {
            Format::Pcm16 => self.synthesize(&frames, Audio::Pcm, &size).await?,
            Format::Opus => {
                self.synthesize(&frames, Audio::Opus(Box::new(Opus::new()?)), &size)
                    .await?
            }
            Format::Mp3 => {
                let (pcm, receiver) = mpsc::channel(4);
                let drain = stream_mp3(&frames, receiver);
                let synthesis = self.synthesize(&frames, Audio::Mp3(pcm), &size);
                tokio::try_join!(synthesis, drain)?.0
            }
        };
        emit(
            &frames,
            Frame::Event(Event::Done {
                response_format: format,
                audio_duration_ms: total_samples * 1000 / u64::from(OUTPUT_RATE),
                processing_ms: started.elapsed().as_millis() as u64,
                text_length: size.chars,
            }),
        )
        .await
    }

    async fn synthesize(
        &self,
        frames: &mpsc::Sender<Frame>,
        mut audio: Audio,
        size: &NarrationSize,
    ) -> Result<u64, Error> {
        let mut completed_chars = 0;
        let mut total_samples = 0;
        for (index, chunk) in vox_tts::narration_chunks(self.text, self.chunk_chars).enumerate() {
            let mut synthesis = self.voice.synthesize(chunk.into())?;
            let mut chunk_samples = 0;
            loop {
                match timeout(OUTPUT_TIMEOUT, synthesis.next_event())
                    .await
                    .map_err(|_| Error::Unavailable)??
                {
                    Some(SynthesisEvent::Audio(pcm))
                        if pcm.sample_rate == OUTPUT_RATE && !pcm.samples.is_empty() =>
                    {
                        if total_samples == 0 {
                            emit(
                                frames,
                                Frame::Event(Event::AudioStart {
                                    sample_rate: OUTPUT_RATE,
                                    response_format: self.format,
                                }),
                            )
                            .await?;
                        }
                        let samples = pcm.samples.len() as u64;
                        let pcm = output::pcm16_samples(pcm.samples)?;
                        audio.write(pcm, frames).await?;
                        chunk_samples += samples;
                        total_samples += samples;
                    }
                    Some(SynthesisEvent::Completed { samples })
                        if samples > 0 && samples == chunk_samples =>
                    {
                        if timeout(OUTPUT_TIMEOUT, synthesis.next_event())
                            .await
                            .map_err(|_| Error::Unavailable)??
                            .is_some()
                        {
                            return Err(Error::Internal);
                        }
                        break;
                    }
                    Some(SynthesisEvent::SpanStarted { .. } | SynthesisEvent::SpanSized { .. }) => {
                        ()
                    }
                    _ => return Err(Error::Internal),
                }
            }
            completed_chars += chunk.chars().count();
            emit(
                frames,
                Frame::Event(Event::Progress {
                    completed_chars,
                    total_chars: size.chars,
                    chunks_completed: index + 1,
                    chunks_total: size.chunks,
                }),
            )
            .await?;
        }
        audio.finish(frames).await?;
        Ok(total_samples)
    }
}

enum Audio {
    Pcm,
    Mp3(mpsc::Sender<Bytes>),
    Opus(Box<Opus>),
}

impl Audio {
    async fn write(
        &mut self,
        pcm: impl Iterator<Item = i16> + Send,
        frames: &mpsc::Sender<Frame>,
    ) -> Result<(), Error> {
        match self {
            Self::Pcm => emit(frames, Frame::Audio(output::pcm16_bytes(pcm))).await,
            Self::Mp3(packets) => packets
                .send(output::pcm16_bytes(pcm))
                .await
                .map_err(|_| Error::Unavailable),
            Self::Opus(opus) => {
                for sample in pcm {
                    opus.samples.push(sample);
                    if opus.samples.len() == OPUS_FRAME_SAMPLES {
                        opus.emit(frames).await?;
                    }
                }
                Ok(())
            }
        }
    }

    async fn finish(self, frames: &mpsc::Sender<Frame>) -> Result<(), Error> {
        if let Self::Opus(mut opus) = self {
            if !opus.samples.is_empty() {
                opus.samples.resize(OPUS_FRAME_SAMPLES, 0);
                opus.emit(frames).await?;
            }
        }
        Ok(())
    }
}

struct Opus {
    encoder: opus::Encoder,
    samples: Vec<i16>,
}

impl Opus {
    fn new() -> Result<Self, Error> {
        let encoder =
            opus::Encoder::new(OUTPUT_RATE, opus::Channels::Mono, opus::Application::Audio)
                .map_err(|_| Error::Unavailable)?;
        Ok(Self {
            encoder,
            samples: Vec::with_capacity(OPUS_FRAME_SAMPLES),
        })
    }

    async fn emit(&mut self, frames: &mpsc::Sender<Frame>) -> Result<(), Error> {
        let mut packet = [0; 1275];
        let length = self
            .encoder
            .encode(&self.samples, &mut packet)
            .map_err(|_| Error::Unavailable)?;
        self.samples.clear();
        emit(
            frames,
            Frame::Audio(Bytes::copy_from_slice(&packet[..length])),
        )
        .await
    }
}

async fn stream_mp3(frames: &mpsc::Sender<Frame>, pcm: mpsc::Receiver<Bytes>) -> Result<(), Error> {
    let packets = output::encode_mp3(ReceiverStream::new(pcm).map(Ok::<_, io::Error>))
        .map_err(|_| Error::Unavailable)?;
    tokio::pin!(packets);
    while let Some(packet) = timeout(OUTPUT_TIMEOUT, packets.next())
        .await
        .map_err(|_| Error::Unavailable)?
    {
        emit(
            frames,
            Frame::Audio(packet.map_err(|_| Error::Unavailable)?),
        )
        .await?;
    }
    Ok(())
}

async fn emit(frames: &mpsc::Sender<Frame>, frame: Frame) -> Result<(), Error> {
    frames.send(frame).await.map_err(|_| Error::Unavailable)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_echoes_requested_voice_and_wire_codec() {
        let Command::Config(config) =
            serde_json::from_str(r#"{"type":"config","response_format":"Opus","chunk_chars":0}"#)
                .unwrap()
        else {
            panic!("expected config");
        };
        assert_eq!(config.chunk_chars.unwrap().count().unwrap(), Some(0));
        assert_eq!(ChunkChars::Text("28".into()).count().unwrap(), Some(28));
        assert!(ChunkChars::Text("invalid".into()).count().is_err());
        let ready = serde_json::to_value(Event::Ready {
            model: "kokoro-tts:v1.0".into(),
            voice: config.voice,
            response_format: Format::parse(config.response_format.as_deref()).unwrap(),
            chunk_chars: 0,
        })
        .unwrap();
        assert_eq!(
            ready,
            serde_json::json!({"type":"ready","model":"kokoro-tts:v1.0","voice":null,"response_format":"opus","chunk_chars":0})
        );
    }

    #[tokio::test]
    async fn opus_sends_unframed_twenty_ms_packets_including_the_final_tail() {
        let (sender, mut frames) = mpsc::channel(4);
        let mut audio = Audio::Opus(Box::new(Opus::new().unwrap()));
        audio
            .write(std::iter::repeat_n(1000, OPUS_FRAME_SAMPLES + 4), &sender)
            .await
            .unwrap();
        audio.finish(&sender).await.unwrap();
        drop(sender);
        let mut decoder = opus::Decoder::new(48_000, opus::Channels::Mono).unwrap();
        let mut pcm = [0i16; 960];
        for _ in 0..2 {
            let Some(Frame::Audio(packet)) = frames.recv().await else {
                panic!("missing Opus packet");
            };
            assert_eq!(decoder.decode(&packet, &mut pcm, false).unwrap(), 960);
        }
        assert!(frames.recv().await.is_none());
    }
}
