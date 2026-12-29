//! Exercise the wire service with a deterministic CPU synthesizer.

use super::*;
use crate::speech::encoder::{OGG_OPUS_RATE, PACKET_IDLE_TIMEOUT};
use std::process::Command;
use tokio::{
    net::TcpListener,
    sync::Notify,
    time::{timeout, Duration},
};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::{Channel, Server};
use vox_runtime::Gpu;
use vox_tts::{Pcm, Synthesizer, Tts};
use wire::{synthesis_service_client::SynthesisServiceClient, SpeechFormat};

const RATE: u32 = 24_000;
const BLOCKS: usize = 6;
const STREAM_DEADLINE: Duration = Duration::from_secs(10);

/// Keep the final block pending until the client receives audio over gRPC.
struct Tone(Arc<Notify>);

enum Block {
    Audio,
    Last,
    Failure,
}

fn samples() -> Vec<f32> {
    (0..RATE).map(|i| (i as f32 * 0.1).sin()).collect()
}

impl Synthesizer for Tone {
    type Prepared = Block;

    fn capabilities(&self) -> vox_tts::Capabilities {
        vox_tts::Capabilities {
            model: "test",
            sample_rate: RATE,
            presets: &[],
            default_voice: Some("tone"),
            reference_voice: false,
        }
    }

    fn validate(&self, _: &vox_tts::Request) -> vox_tts::Result<()> {
        Ok(())
    }

    async fn prepare(&self, text: String, _: Arc<vox_tts::Request>) -> vox_tts::Result<Vec<Block>> {
        let mut blocks: Vec<_> = (1..BLOCKS).map(|_| Block::Audio).collect();
        blocks.push(if text.contains("Fail") {
            Block::Failure
        } else {
            Block::Last
        });
        Ok(blocks)
    }

    async fn synthesize(&self, block: Block) -> vox_tts::Result<Pcm> {
        match block {
            Block::Audio => (),
            Block::Last => self.0.notified().await,
            Block::Failure => {
                self.0.notified().await;
                return Err(vox_tts::Error::Closed);
            }
        }
        Ok(Pcm {
            samples: samples(),
            sample_rate: RATE,
        })
    }
}

struct Fixture(Tts<Tone>);

#[tonic::async_trait]
impl SynthesisService for Fixture {
    type SynthesizeStream = AudioStream;

    async fn synthesize(
        &self,
        request: Request<wire::SynthesizeRequest>,
    ) -> Result<Response<AudioStream>, Status> {
        synthesize(request, |req| async move {
            let options = vox_tts::Request {
                usage: vox_tts::Usage::Article,
                voice: vox_tts::Voice::Default,
                speed: req.speed,
                language: None,
                generation: req.generation,
            };
            self.0
                .synthesize_text(options, req.input)
                .map_err(speech::Error::from)
        })
        .await
    }

    async fn list_voices(
        &self,
        _: Request<wire::ListVoicesRequest>,
    ) -> Result<Response<wire::ListVoicesResponse>, Status> {
        unreachable!()
    }

    async fn create_voice(
        &self,
        _: Request<wire::CreateVoiceRequest>,
    ) -> Result<Response<wire::CreateVoiceResponse>, Status> {
        unreachable!()
    }

    async fn delete_voice(
        &self,
        _: Request<wire::DeleteVoiceRequest>,
    ) -> Result<Response<wire::DeleteVoiceResponse>, Status> {
        unreachable!()
    }
}

async fn client(release: Arc<Notify>) -> SynthesisServiceClient<Channel> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let tts = Tts::new(Gpu::start().unwrap(), Tone(release)).unwrap();
    tokio::spawn(
        Server::builder()
            .add_service(SynthesisServiceServer::new(Fixture(tts)))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    SynthesisServiceClient::connect(address).await.unwrap()
}

fn request() -> wire::SynthesizeRequest {
    wire::SynthesizeRequest {
        input: "Hello.".into(),
        ..Default::default()
    }
}

async fn collect(req: wire::SynthesizeRequest, rate: i32) -> Vec<u8> {
    timeout(STREAM_DEADLINE, read_audio(req, rate))
        .await
        .expect("expected audio before synthesis completed")
}

async fn read_audio(req: wire::SynthesizeRequest, rate: i32) -> Vec<u8> {
    let release = Arc::new(Notify::new());
    let expected = req.format;
    let mut stream = client(release.clone())
        .await
        .synthesize(req)
        .await
        .unwrap()
        .into_inner();
    let mut bytes = vec![];
    let mut finished = false;
    while let Some(chunk) = stream.message().await.unwrap() {
        assert!(!finished, "chunk after final");
        assert_eq!(chunk.format, expected);
        assert_eq!(chunk.sample_rate, rate);
        assert!(!chunk.audio.is_empty());
        if bytes.is_empty() {
            assert!(!chunk.is_final);
            release.notify_one();
        }
        bytes.extend(chunk.audio);
        finished = chunk.is_final;
    }
    assert!(finished);
    bytes
}

#[tokio::test]
async fn unset_format_preserves_every_float32_sample() {
    let req = request();
    assert_eq!(req.format, SpeechFormat::Pcm as i32);
    let bytes = collect(req, RATE as i32).await;
    let expected = samples()
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>()
        .repeat(BLOCKS);
    assert_eq!(bytes.len(), expected.len());
    assert!(bytes == expected, "PCM bytes changed");
}

#[tokio::test]
async fn unknown_format_is_invalid() {
    let req = wire::SynthesizeRequest {
        format: 99,
        ..request()
    };
    let error = client(Arc::new(Notify::new()))
        .await
        .synthesize(req)
        .await
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
}

#[tokio::test]
async fn mp3_is_mono_at_the_synthesis_rate() {
    probe(SpeechFormat::Mp3, "mp3", RATE as i32).await;
}

#[tokio::test]
async fn ogg_opus_is_mono_at_the_opus_clock_rate() {
    probe(SpeechFormat::Opus, "opus", OGG_OPUS_RATE as i32).await;
}

async fn probe(format: SpeechFormat, codec: &str, rate: i32) {
    let bytes = collect(
        wire::SynthesizeRequest {
            format: format as i32,
            ..request()
        },
        rate,
    )
    .await;
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), bytes).unwrap();
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "json",
        ])
        .arg(file.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let audio = &report["streams"][0];
    assert_eq!(audio["codec_name"], codec);
    assert_eq!(audio["sample_rate"], rate.to_string());
    assert_eq!(audio["channels"], 1);
}

#[tokio::test]
async fn late_failure_preserves_the_error_without_a_final_chunk() {
    let chunks = tokio_stream::iter([
        Ok(wire::AudioChunk::default()),
        Ok(wire::AudioChunk::default()),
        Err(Status::unavailable("interrupted")),
    ]);
    let mut stream = finalize(chunks);
    assert!(!stream.next().await.unwrap().unwrap().is_final);
    let status = stream.next().await.unwrap().unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn mp3_reports_mid_synthesis_failure_in_trailers() {
    timeout(STREAM_DEADLINE, interrupted_mp3()).await.unwrap();
}

async fn interrupted_mp3() {
    let release = Arc::new(Notify::new());
    let req = wire::SynthesizeRequest {
        format: SpeechFormat::Mp3 as i32,
        input: "Fail.".into(),
        ..request()
    };
    let mut stream = client(release.clone())
        .await
        .synthesize(req)
        .await
        .unwrap()
        .into_inner();
    let first = stream.message().await.unwrap().unwrap();
    assert!(!first.is_final);
    release.notify_one();
    loop {
        match stream.message().await {
            Ok(Some(chunk)) => assert!(!chunk.is_final),
            Ok(None) => panic!("missing failure trailers"),
            Err(status) => {
                assert_eq!(status.code(), tonic::Code::Unavailable);
                break;
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn stalled_client_releases_the_producer_without_polling_the_response() {
    let (sender, source) = tokio::sync::mpsc::channel(4);
    for _ in 0..4 {
        sender.try_send(Ok(wire::AudioChunk::default())).unwrap();
    }
    let mut stream = encoded_stream(tokio_stream::wrappers::ReceiverStream::new(source));
    timeout(
        PACKET_IDLE_TIMEOUT + Duration::from_secs(1),
        sender.closed(),
    )
    .await
    .expect("producer still held");
    assert!(!stream.next().await.unwrap().unwrap().is_final);
    assert_eq!(
        stream.next().await.unwrap().unwrap_err().code(),
        tonic::Code::DeadlineExceeded
    );
}

#[tokio::test(start_paused = true)]
async fn stalled_encoder_ends_with_deadline_exceeded() {
    let mut stream = encoded_stream(tokio_stream::pending());
    let error = timeout(PACKET_IDLE_TIMEOUT + Duration::from_secs(1), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
}
