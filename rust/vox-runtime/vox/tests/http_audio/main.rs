//! HTTP audio and live gRPC acceptance against one running Vox on an isolated GPU.

#![cfg(target_os = "linux")]

mod audio_capacity;
mod client_processes;
mod discovery;
mod environment;
mod grpc_audio;
#[path = "../support/isis.rs"]
mod isis;
mod live_call;
mod memory_trim;
mod model_errors;
mod model_listing;
mod pond_control;
mod realtime_stt;
mod speech_context;
mod speech_formats;
mod transcript_text;
mod websocket_audio;

use crate::audio_capacity::wait_for_audio_capacity;
use crate::client_processes::{curl, sdk_transcribe};
use crate::discovery::{verify_grpc_discovery, verify_http_discovery};
use crate::environment::required_env;
use crate::grpc_audio::verify_audio_rpcs;
use crate::live_call::LiveCall;
use crate::memory_trim::verify_memory_report;
use crate::model_errors::{verify_conversation_model_errors, verify_http_model_errors};
use crate::model_listing::{verify_loaded_models, verify_model_details};
use crate::pond_control::verify_pond_control;
use crate::realtime_stt::verify_realtime_stt;
use crate::speech_context::{verify_long_speech_context, verify_speech_context};
use crate::speech_formats::verify_speech_formats;
use crate::transcript_text::normalize;
use crate::websocket_audio::{
    verify_narration_socket, verify_realtime_socket, verify_recording_socket,
};
use axum::http::StatusCode;
use std::env;
use std::path::PathBuf;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::process::Command;
use tokio::time::timeout;
use vox_stt::SmartTurn;

pub(crate) const UPLOAD_BYTES: usize = 4 * 1024 * 1024;

pub(crate) const EXPECTED: &str =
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
    let with_context = assets.join("speech-context").is_dir();
    let with_annotation = env::var_os("VOX_ANNOTATION_BRIDGE").is_some();
    if with_context {
        engine
            .configure_speech_context(&assets.join("speech-context"))
            .await
            .unwrap();
    }
    if with_annotation {
        engine
            .configure_annotation(
                required_env("VOX_ANNOTATION_PYTHON").into(),
                required_env("VOX_ANNOTATION_BRIDGE").into(),
            )
            .await
            .unwrap();
    }
    isis::install().await;
    let engine = std::sync::Arc::new(engine);
    let smart_turn = SmartTurn::load(&assets.join("smart-turn.onnx")).unwrap();
    smart_turn.warm().await.unwrap();
    let http = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let grpc = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", http.local_addr().unwrap());
    let grpc_url = format!("http://{}", grpc.local_addr().unwrap());
    let rtc = vox::rtc::Rtc::new(
        engine.clone(),
        smart_turn.clone(),
        vox::rtc::Settings {
            udp: "0.0.0.0:0".parse().unwrap(),
            ice: vox::rtc::Ice::default(),
            trace_negotiation: false,
        },
    )
    .unwrap();
    let app = vox::http::served_app(
        engine.clone(),
        &rtc,
        isis::access(),
        UPLOAD_BYTES,
        "https://client.example",
    )
    .await
    .unwrap();
    let http_server = tokio::spawn(async move {
        axum::serve(
            http,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap()
    });
    let grpc_server = tokio::spawn(vox::grpc::serve_with_rtc_upload_limit(
        engine.clone(),
        smart_turn,
        rtc,
        grpc,
        isis::access(),
        UPLOAD_BYTES,
        vox::shutdown::ShutdownSignal::never(),
    ));
    timeout(Duration::from_secs(10), verify_grpc_discovery(&grpc_url))
        .await
        .unwrap();
    verify_http_discovery(&base_url).await;
    for route in ["health", "healthz", "v1/health", "readyz"] {
        let url = format!("{base_url}/{route}");
        let health = curl([url.as_str()]).await;
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&health).unwrap(),
            serde_json::json!({"status":"ok"}),
            "{route}"
        );
    }
    let bootstrap = bootstrap_session(&base_url).await;
    assert!(bootstrap["session_id"]
        .as_str()
        .is_some_and(|id| !id.is_empty()));
    assert!(bootstrap["attach_ttl_seconds"]
        .as_u64()
        .is_some_and(|ttl| ttl > 0));
    let conversation_ticket = socket_ticket(&base_url).await["socket_ticket"]
        .as_str()
        .unwrap()
        .to_owned();
    timeout(
        Duration::from_secs(30),
        verify_pond_control(
            &base_url,
            bootstrap["session_id"].as_str().unwrap(),
            [
                bootstrap["socket_ticket"].as_str().unwrap(),
                conversation_ticket.as_str(),
            ],
        ),
    )
    .await
    .expect("PondSocket control regression timed out");
    verify_loaded_models(&base_url, &grpc_url).await;
    verify_memory_report(&base_url).await;
    verify_model_details(&base_url, &grpc_url, &assets.join("kokoro")).await;
    verify_http_model_errors(&base_url, &fixture).await;
    timeout(
        Duration::from_secs(30),
        verify_conversation_model_errors(&grpc_url),
    )
    .await
    .unwrap();
    timeout(
        Duration::from_secs(90),
        verify_audio_rpcs(&grpc_url, &fixture, with_context, with_annotation),
    )
    .await
    .unwrap();
    if with_context {
        verify_speech_context(&base_url, &fixture).await;
    }

    let recording = tempfile::tempdir().unwrap();
    let long_audio = recording.path().join("recording.m4a");
    let status = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-stream_loop", "-1", "-i"])
        .arg(&fixture)
        .args(["-t", "45", "-c:a", "aac"])
        .arg(&long_audio)
        .status()
        .await
        .unwrap();
    assert!(status.success());
    if with_context {
        verify_long_speech_context(&base_url, &long_audio).await;
    }
    let live_pcm = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&fixture)
        .args(["-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
        .output()
        .await
        .unwrap();
    assert!(live_pcm.status.success() && live_pcm.stdout.len() > 640);
    timeout(
        Duration::from_secs(90),
        verify_realtime_stt(&grpc_url, &live_pcm.stdout, with_context, with_annotation),
    )
    .await
    .unwrap();
    verify_realtime_socket(&base_url, &fixture, with_context).await;

    if with_annotation {
        wait_for_audio_capacity(&engine).await;
        let mut annotated_call = timeout(
            Duration::from_secs(5),
            LiveCall::open(grpc_url.clone(), false),
        )
        .await
        .expect("annotated live gRPC session did not open");
        timeout(
            Duration::from_secs(30),
            annotated_call.final_transcript(&live_pcm.stdout, true),
        )
        .await
        .expect("annotated live final did not arrive");
        drop(annotated_call);
    }

    wait_for_audio_capacity(&engine).await;
    let mut live_call = timeout(
        Duration::from_secs(5),
        LiveCall::open(grpc_url, with_context),
    )
    .await
    .expect("live gRPC session did not open for mixed-load acceptance");
    assert_eq!(engine.stt.load().live_sessions, 1);
    let speech_url = format!("{base_url}/v1/audio/speech");
    let transcribe = sdk_transcribe(&base_url, &long_audio, with_annotation);
    let credential = isis::header("POST", &speech_url);
    let synthesize = curl([
        "-H",
        &credential,
        "-H",
        "Content-Type: application/json",
        "-d",
        r#"{"input":"A short example for Rust Vox.","voice":"af_heart"}"#,
        &speech_url,
    ]);
    let live_turn = timeout(
        Duration::from_secs(60),
        live_call.exchange(&live_pcm.stdout),
    );
    let (transcript, wav, live_result) = tokio::join!(transcribe, synthesize, live_turn);
    live_result.expect("live gRPC did not finish during HTTP audio acceptance");
    assert_eq!(engine.stt.load().live_sessions, 1);
    drop(live_call);
    wait_for_audio_capacity(&engine).await;
    let readiness = curl([format!("{base_url}/readyz").as_str()]).await;
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&readiness).unwrap(),
        serde_json::json!({"status":"ok"}),
    );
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

    verify_speech_formats(&speech_url).await;
    verify_narration_socket(&base_url).await;
    verify_recording_socket(&base_url, &fixture).await;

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

/// Creates an RTC session as the acceptance caller, returning its bootstrap
/// with the socket ticket.
async fn bootstrap_session(base_url: &str) -> serde_json::Value {
    post_as_caller(&format!("{base_url}/v1/rtc/sessions")).await
}

/// Issues the acceptance caller a socket ticket for a PCM conversation,
/// without an RTC session.
async fn socket_ticket(base_url: &str) -> serde_json::Value {
    post_as_caller(&format!("{base_url}/v1/socket/tickets")).await
}

/// Posts an empty body to `url` as the acceptance caller and parses the JSON
/// reply.
async fn post_as_caller(url: &str) -> serde_json::Value {
    let credential = isis::header("POST", url);
    let reply = curl(["-X", "POST", "-H", credential.as_str(), url]).await;
    serde_json::from_slice(&reply).unwrap()
}
