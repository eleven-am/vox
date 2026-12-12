#![cfg(target_os = "linux")]

use std::{env, path::PathBuf, process::Stdio, time::Duration};

use axum::http::StatusCode;
use tokio::{net::TcpListener, process::Command, time::timeout};
use vox::grpc::wire;
use vox::grpc::wire::conversation_service_client::ConversationServiceClient;
use vox::grpc::wire::{
    converse_client_message::Msg as Client, converse_server_message::Msg as Server,
};
use vox::grpc::wire::{
    health_service_client::HealthServiceClient, model_service_client::ModelServiceClient,
    streaming_service_client::StreamingServiceClient,
    synthesis_service_client::SynthesisServiceClient,
    transcription_service_client::TranscriptionServiceClient,
};
use vox_stt::SmartTurn;

const KEY: &str = "local-http-audio-test";
const EXPECTED: &str =
    "ask not what your country can do for you ask what you can do for your country";

#[tokio::test]
#[ignore = "requires bundled CUDA assets and an isolated NVIDIA GPU"]
async fn http_audio_and_live_grpc_share_one_running_vox() {
    let assets = PathBuf::from(required_env("VOX_HTTP_TEST_ASSETS"));
    let parakeet = assets.join("parakeet");
    let silero = PathBuf::from(required_env("VOX_HTTP_TEST_SILERO"));
    let binaries = PathBuf::from(required_env("VOX_CUDA_TEST_BIN_DIR"));
    let fixture = parakeet.join("source.wav");
    let mut engine = vox::Vox::start(
        vox_stt::Config {
            cuda_worker: binaries.join("vox-stt-cuda-worker"),
            cuda_device: 0,
            parakeet_directory: parakeet,
            silero_model: silero,
            cuda_warmup_wav: fixture.clone(),
            limits: Default::default(),
        },
        vox_tts::KokoroConfig {
            cuda_worker: binaries.join("vox-kokoro-cuda-worker"),
            cuda_device: 0,
            model_directory: assets.join("kokoro"),
        },
        None,
    )
    .unwrap();
    let with_context = env::var_os("VOX_SPEECH_CONTEXT_BRIDGE").is_some();
    if with_context {
        engine
            .configure_speech_context(
                PathBuf::from(required_env("VOX_SPEECH_CONTEXT_PYTHON")),
                PathBuf::from(required_env("VOX_SPEECH_CONTEXT_BRIDGE")),
            )
            .await
            .unwrap();
    }
    let engine = std::sync::Arc::new(engine);
    let smart_turn = SmartTurn::load(&assets.join("smart-turn.onnx")).unwrap();
    smart_turn.warm().await.unwrap();
    let http = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let grpc = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", http.local_addr().unwrap());
    let grpc_url = format!("http://{}", grpc.local_addr().unwrap());
    let rtc = vox::rtc::Rtc::from_env(engine.clone(), smart_turn.clone()).unwrap();
    let app = vox::http::router(engine.clone(), Some(KEY.into()), 4 * 1024 * 1024)
        .unwrap()
        .merge(rtc.router(Some(KEY.into())).await.unwrap());
    let http_server = tokio::spawn(async move { axum::serve(http, app).await.unwrap() });
    let grpc_server = tokio::spawn(vox::grpc::serve_listener(
        engine.clone(),
        smart_turn,
        grpc,
        Some(KEY.into()),
    ));
    for route in ["health", "healthz", "v1/health", "readyz"] {
        let url = format!("{base_url}/{route}");
        let health = curl([url.as_str()]).await;
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&health).unwrap(),
            serde_json::json!({"status":"ok"}),
            "{route}"
        );
    }
    let rtc_url = format!("{base_url}/v1/rtc/sessions?api_key={KEY}");
    let bootstrap = curl(["-X", "POST", rtc_url.as_str()]).await;
    let bootstrap: serde_json::Value = serde_json::from_slice(&bootstrap).unwrap();
    assert!(bootstrap["session_id"]
        .as_str()
        .is_some_and(|id| !id.is_empty()));
    assert!(bootstrap["attach_ttl_seconds"]
        .as_u64()
        .is_some_and(|ttl| ttl > 0));
    let mut health = HealthServiceClient::connect(grpc_url.clone())
        .await
        .unwrap();
    let mut request = tonic::Request::new(wire::HealthRequest {});
    request
        .metadata_mut()
        .insert("x-api-key", KEY.parse().unwrap());
    assert_eq!(
        health.health(request).await.unwrap().into_inner().status,
        "ok"
    );
    let mut models = ModelServiceClient::connect(grpc_url.clone()).await.unwrap();
    let mut request = tonic::Request::new(wire::ListModelsRequest {});
    request
        .metadata_mut()
        .insert("x-api-key", KEY.parse().unwrap());
    let models = models.list(request).await.unwrap().into_inner();
    assert!(models
        .models
        .iter()
        .any(|model| model.name == "kokoro-tts:v1.0"));
    timeout(
        Duration::from_secs(30),
        verify_audio_rpcs(&grpc_url, &fixture, with_context),
    )
    .await
    .unwrap();
    if with_context {
        let endpoint = format!("{base_url}/v1/audio/transcriptions");
        let file = format!("file=@{}", fixture.display());
        let context = curl([
            "-H",
            "Authorization: Bearer local-http-audio-test",
            "-F",
            &file,
            "-F",
            "speech_context=true",
            &endpoint,
        ])
        .await;
        let payload: serde_json::Value = serde_json::from_slice(&context).unwrap();
        assert_eq!(normalize(payload["text"].as_str().unwrap()), EXPECTED);
        assert_eq!(payload["speech_context"]["schema_version"], 2);
        assert_eq!(payload["speech_context"]["status"], "complete");
    }

    let recording = tempfile::tempdir().unwrap();
    let long_audio = recording.path().join("recording.m4a");
    let status = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-stream_loop", "-1", "-i"])
        .arg(&fixture)
        .args(["-t", "31", "-c:a", "aac"])
        .arg(&long_audio)
        .status()
        .await
        .unwrap();
    assert!(status.success());
    let live_pcm = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&fixture)
        .args(["-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
        .output()
        .await
        .unwrap();
    assert!(live_pcm.status.success() && live_pcm.stdout.len() > 640);
    timeout(
        Duration::from_secs(30),
        verify_realtime_stt(&grpc_url, &live_pcm.stdout),
    )
    .await
    .unwrap();

    let speech_url = format!("{base_url}/v1/audio/speech");
    let transcribe = sdk_transcribe(&base_url, &long_audio);
    let synthesize = curl([
        "-H",
        "Authorization: Bearer local-http-audio-test",
        "-H",
        "Content-Type: application/json",
        "-d",
        r#"{"input":"A short example for Rust Vox.","voice":"af_heart"}"#,
        &speech_url,
    ]);
    let live_call = timeout(
        Duration::from_secs(60),
        verify_live(grpc_url, &live_pcm.stdout, with_context),
    );
    let (transcript, wav, live_result) = tokio::join!(transcribe, synthesize, live_call);
    live_result.expect("live gRPC did not finish during HTTP audio acceptance");
    let transcript: serde_json::Value = serde_json::from_slice(&transcript).unwrap();
    assert!(
        normalize(transcript["text"].as_str().unwrap())
            .matches(EXPECTED)
            .count()
            >= 2
    );
    assert_eq!(transcript.as_object().unwrap().len(), 1);
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(
        u32::from_le_bytes(wav[40..44].try_into().unwrap()),
        u32::MAX
    );
    assert!(wav.len() > 44);

    let mp3 = curl([
        "-H",
        "Authorization: Bearer local-http-audio-test",
        "-H",
        "Content-Type: application/json",
        "-d",
        r#"{"input":"A short MP3 audio clip.","model":"kokoro-tts:v1.0","voice":"af_heart","response_format":"mp3"}"#,
        &speech_url,
    ])
    .await;
    assert!(mp3.starts_with(b"ID3") || mp3.starts_with(&[0xff]));
    let pcm = curl([
        "-H",
        "Authorization: Bearer local-http-audio-test",
        "-H",
        "Content-Type: application/json",
        "-d",
        r#"{"input":"A raw audio clip.","response_format":"pcm"}"#,
        &speech_url,
    ])
    .await;
    assert!(pcm.len() > 200 && pcm.len() % 2 == 0 && pcm.iter().any(|byte| *byte != 0));

    let response = Command::new("curl")
        .args([
            "-sS",
            "-X",
            "POST",
            &speech_url,
            "-o",
            "/dev/null",
            "-w",
            "%{http_code}",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(
        response.stdout,
        StatusCode::UNAUTHORIZED.as_str().as_bytes()
    );
    http_server.abort();
    grpc_server.abort();
    engine.shutdown().await;
}

async fn verify_audio_rpcs(address: &str, fixture: &std::path::Path, with_context: bool) {
    let mut stt = TranscriptionServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let audio = tokio::fs::read(fixture).await.unwrap();
    let transcript = stt
        .transcribe(authenticated(wire::TranscribeRequest {
            audio,
            language: "en".into(),
            model: "parakeet".into(),
            speech_context: with_context,
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(normalize(&transcript.text), EXPECTED);
    assert!(transcript.duration_ms > 0);
    assert!(!transcript.segments.is_empty());
    if with_context {
        assert_complete_context(transcript.speech_context);
    } else {
        assert!(transcript.speech_context.is_none());
    }

    let mut tts = SynthesisServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let mut audio = tts
        .synthesize(authenticated(wire::SynthesizeRequest {
            input: "This is a streamed synthesis check.".into(),
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    let mut completed = false;
    let mut samples = 0;
    while let Some(chunk) = audio.message().await.unwrap() {
        assert!(!completed, "received audio after the final chunk");
        assert_eq!(chunk.sample_rate, 24_000);
        assert_eq!(chunk.audio.len() % 4, 0);
        samples += chunk.audio.len() / 4;
        completed = chunk.is_final;
    }
    assert!(completed && samples > 0);
}

fn authenticated<T>(value: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(value);
    request
        .metadata_mut()
        .insert("x-api-key", KEY.parse().unwrap());
    request
}

async fn verify_realtime_stt(address: &str, pcm: &[u8]) {
    use wire::stream_input::Msg as Input;
    use wire::stream_output::Msg as Output;

    let mut client = StreamingServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let (sender, receiver) = tokio::sync::mpsc::channel(2);
    sender
        .send(wire::StreamInput {
            msg: Some(Input::Config(wire::StreamConfig {
                sample_rate: 16_000,
                ..Default::default()
            })),
        })
        .await
        .unwrap();
    let mut output = client
        .stream_transcribe(authenticated(tokio_stream::wrappers::ReceiverStream::new(
            receiver,
        )))
        .await
        .unwrap()
        .into_inner();
    assert!(matches!(
        output.message().await.unwrap().unwrap().msg,
        Some(Output::Ready(_))
    ));
    let feed = async move {
        for packet in pcm.chunks(640) {
            sender
                .send(wire::StreamInput {
                    msg: Some(Input::Audio(wire::AudioFrame {
                        pcm16: packet.to_vec(),
                        sample_rate: 16_000,
                    })),
                })
                .await
                .unwrap();
        }
        sender
            .send(wire::StreamInput {
                msg: Some(Input::EndOfStream(wire::EndOfStream {})),
            })
            .await
            .unwrap();
    };
    let receive = async {
        let mut transcripts = Vec::new();
        while let Some(event) = output.message().await.unwrap() {
            match event.msg.unwrap() {
                Output::Transcript(result) => {
                    assert!(!result.is_partial);
                    assert!(result.end_ms > result.start_ms);
                    transcripts.push(result.text);
                }
                Output::Error(error) => panic!("{}", error.message),
                _ => (),
            }
        }
        assert_eq!(normalize(&transcripts.join(" ")), EXPECTED);
    };
    tokio::join!(feed, receive);
}

async fn verify_live(address: String, pcm: &[u8], with_context: bool) {
    let mut client = ConversationServiceClient::connect(address).await.unwrap();
    let (sender, receiver) = tokio::sync::mpsc::channel(2);
    sender
        .send(wire::ConverseClientMessage {
            msg: Some(Client::SessionUpdate(wire::ConversationSessionUpdate {
                sample_rate: 16_000,
                turn_previews: true,
                speech_context: with_context,
                ..Default::default()
            })),
        })
        .await
        .unwrap();
    let mut request = tonic::Request::new(tokio_stream::wrappers::ReceiverStream::new(receiver));
    request
        .metadata_mut()
        .insert("x-api-key", KEY.parse().unwrap());
    let mut reply = client.converse(request).await.unwrap().into_inner();
    let event = timeout(Duration::from_secs(5), reply.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(event.msg, Some(Server::SessionCreated(event)) if event.turn_previews));
    let send_audio = async {
        let trailing = vec![0; 16_000 * 2 * 5];
        let mut clock = tokio::time::interval(Duration::from_millis(20));
        for packet in pcm.chunks(640).chain(trailing.chunks(640)) {
            clock.tick().await;
            send(
                &sender,
                Client::AudioAppend(wire::ConversationAudioAppend {
                    pcm16: packet.to_vec(),
                    sample_rate: 16_000,
                }),
            )
            .await;
        }
    };
    let final_text = async {
        loop {
            match reply.message().await.unwrap().unwrap().msg.unwrap() {
                Server::TranscriptDone(event) => {
                    if with_context {
                        assert_complete_context(event.speech_context);
                    } else {
                        assert!(event.speech_context.is_none());
                    }
                    break event.transcript;
                }
                Server::Error(error) => panic!("{}: {}", error.code, error.message),
                _ => (),
            }
        }
    };
    let ((), final_text) = tokio::join!(send_audio, final_text);
    assert_eq!(normalize(&final_text), EXPECTED);
    let generation_id = "http-overlap".to_owned();
    send(
        &sender,
        Client::ResponseStart(wire::ConversationResponseStart {
            generation_id: generation_id.clone(),
            ..Default::default()
        }),
    )
    .await;
    send(
        &sender,
        Client::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation_id.clone(),
            delta: "This reply came through the live gRPC listener.".into(),
            ..Default::default()
        }),
    )
    .await;
    send(
        &sender,
        Client::ResponseCommit(wire::ConversationResponseCommit { generation_id }),
    )
    .await;
    loop {
        match reply.message().await.unwrap().unwrap().msg.unwrap() {
            Server::AudioDelta(event) => {
                assert_eq!(event.sample_rate, 16_000);
                assert!(!event.audio.is_empty());
                break;
            }
            Server::Error(error) => panic!("{}: {}", error.code, error.message),
            _ => (),
        }
    }
}

fn assert_complete_context(context: Option<prost_types::Struct>) {
    let context = context.expect("missing speech context");
    assert_eq!(
        context.fields["status"].kind,
        Some(prost_types::value::Kind::StringValue("complete".into()))
    );
    for field in ["emotions", "vocal", "sounds"] {
        assert!(matches!(
            context.fields[field].kind,
            Some(prost_types::value::Kind::ListValue(_))
        ));
    }
}

async fn send(sender: &tokio::sync::mpsc::Sender<wire::ConverseClientMessage>, msg: Client) {
    sender
        .send(wire::ConverseClientMessage { msg: Some(msg) })
        .await
        .unwrap();
}

fn normalize(text: &str) -> String {
    text.split_whitespace()
        .map(|word| {
            word.trim_matches(|symbol: char| symbol.is_ascii_punctuation())
                .to_ascii_lowercase()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

async fn curl<'a>(arguments: impl IntoIterator<Item = &'a str>) -> Vec<u8> {
    let output = Command::new("curl")
        .args(["--fail-with-body", "-sS", "--max-time", "180"])
        .args(arguments)
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "curl failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

async fn sdk_transcribe(base_url: &str, recording: &std::path::Path) -> Vec<u8> {
    let sdk_url = format!("{base_url}/v1");
    let output = Command::new("python3")
        .args([
            "-B",
            "-c",
            r#"
import sys
from openai import OpenAI

client = OpenAI(base_url=sys.argv[1], api_key=sys.argv[2], timeout=180, max_retries=0)
with open(sys.argv[3], "rb") as audio:
    result = client.audio.transcriptions.create(file=audio, model="parakeet-stt:tdt-0.6b-v3")
print(result.model_dump_json(exclude_unset=True))
"#,
            &sdk_url,
            KEY,
        ])
        .arg(recording)
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "OpenAI SDK failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn required_env(name: &str) -> String {
    env::var(name).unwrap_or_else(|_| panic!("Set {name} for isolated HTTP audio acceptance"))
}
