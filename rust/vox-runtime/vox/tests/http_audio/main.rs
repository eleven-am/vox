//! HTTP audio and live gRPC acceptance against one running Vox on an isolated GPU.

#![cfg(target_os = "linux")]

mod audio_capacity;
mod client_processes;
mod discovery;
mod environment;
mod grpc_audio;
mod live_call;
mod memory_trim;
mod model_errors;
mod pond_control;
mod realtime_stt;
mod transcript_text;
mod websocket_audio;

use crate::audio_capacity::wait_for_audio_capacity;
use crate::client_processes::{curl, sdk_transcribe};
use crate::discovery::{verify_grpc_discovery, verify_http_discovery};
use crate::environment::required_env;
use crate::grpc_audio::{authenticated, verify_audio_rpcs};
use crate::live_call::LiveCall;
use crate::memory_trim::verify_trim_contract;
use crate::model_errors::{verify_conversation_model_errors, verify_http_model_errors};
use crate::pond_control::verify_pond_control;
use crate::realtime_stt::verify_realtime_stt;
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
use vox::grpc::wire;
use vox::grpc::wire::health_service_client::HealthServiceClient;
use vox::grpc::wire::model_service_client::ModelServiceClient;
use vox_stt::SmartTurn;

pub(crate) const KEY: &str = "local-http-audio-test";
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
    let with_context = env::var_os("VOX_SPEECH_CONTEXT_BRIDGE").is_some();
    let with_annotation = env::var_os("VOX_ANNOTATION_BRIDGE").is_some();
    if with_context {
        engine
            .configure_speech_context(
                PathBuf::from(required_env("VOX_SPEECH_CONTEXT_PYTHON")),
                PathBuf::from(required_env("VOX_SPEECH_CONTEXT_BRIDGE")),
            )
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
    let app = vox::http::with_request_policy(
        vox::http::router(engine.clone(), Some(KEY.into()), UPLOAD_BYTES)
            .unwrap()
            .merge(rtc.router(Some(KEY.into())).await.unwrap()),
        "https://client.example",
    )
    .unwrap();
    let http_server = tokio::spawn(async move { axum::serve(http, app).await.unwrap() });
    let grpc_server = tokio::spawn(vox::grpc::serve_with_rtc_upload_limit(
        engine.clone(),
        smart_turn,
        rtc,
        grpc,
        Some(KEY.into()),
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
    let rtc_url = format!("{base_url}/v1/rtc/sessions?api_key={KEY}");
    let bootstrap = curl(["-X", "POST", rtc_url.as_str()]).await;
    let bootstrap: serde_json::Value = serde_json::from_slice(&bootstrap).unwrap();
    assert!(bootstrap["session_id"]
        .as_str()
        .is_some_and(|id| !id.is_empty()));
    assert!(bootstrap["attach_ttl_seconds"]
        .as_u64()
        .is_some_and(|ttl| ttl > 0));
    timeout(
        Duration::from_secs(30),
        verify_pond_control(&base_url, bootstrap["session_id"].as_str().unwrap()),
    )
    .await
    .expect("PondSocket control regression timed out");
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
    let loaded = health
        .list_loaded(authenticated(wire::ListLoadedRequest {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        loaded
            .models
            .iter()
            .map(|model| model.name.as_str())
            .collect::<Vec<_>>(),
        ["parakeet-stt", "kokoro-tts"]
    );
    assert!(loaded.models.iter().all(|model| model.device == "cuda"
        && model.loaded_at > 0.0
        && model.last_used >= model.loaded_at
        && model.ref_count == 0));
    let loaded_url = format!("{base_url}/v1/models/loaded");
    let loaded_json: serde_json::Value = serde_json::from_slice(
        &curl([
            "-H",
            "Authorization: Bearer local-http-audio-test",
            &loaded_url,
        ])
        .await,
    )
    .unwrap();
    assert_eq!(
        loaded_json["models"].as_array().unwrap().len(),
        loaded.models.len()
    );
    for (http, grpc) in loaded_json["models"]
        .as_array()
        .unwrap()
        .iter()
        .zip(&loaded.models)
    {
        assert_eq!(http["name"], grpc.name);
        assert_eq!(http["tag"], grpc.tag);
        assert_eq!(http["type"], grpc.r#type);
        assert_eq!(http["ref_count"], grpc.ref_count);
    }
    let memory_url = format!("{base_url}/v1/system/memory");
    let memory: serde_json::Value = serde_json::from_slice(
        &curl([
            "-H",
            "Authorization: Bearer local-http-audio-test",
            &memory_url,
        ])
        .await,
    )
    .unwrap();
    assert!(memory["process"]["rss_bytes"].as_u64().unwrap() > 0);
    assert!(memory["models"].as_array().unwrap().iter().all(|model| {
        let worker = &model["backend_memory"];
        let current = worker["rss_bytes"].as_u64().unwrap();
        let peak = worker["peak_rss_bytes"].as_u64().unwrap();
        current > 0 && peak >= current
    }));
    assert_eq!(memory["active_model_count"], 0);
    verify_trim_contract(&base_url, &memory).await;
    let mut models = ModelServiceClient::connect(grpc_url.clone()).await.unwrap();
    let mut request = tonic::Request::new(wire::ListModelsRequest {});
    request
        .metadata_mut()
        .insert("x-api-key", KEY.parse().unwrap());
    let listed = models.list(request).await.unwrap().into_inner();
    let kokoro = listed
        .models
        .iter()
        .find(|model| model.name == "kokoro-tts:v1.0")
        .unwrap();
    let shown = models
        .show(authenticated(wire::ShowRequest {
            name: "kokoro".into(),
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(shown.name, "kokoro");
    assert_eq!(shown.config["device"], "cuda");
    assert_eq!(shown.layers.len(), 3);
    assert!(kokoro.size_bytes > 0);
    assert_eq!(
        shown.layers.iter().map(|layer| layer.size).sum::<i64>(),
        kokoro.size_bytes
    );
    let model_url = format!("{base_url}/v1/models/kokoro");
    let body = curl([
        "-H",
        "Authorization: Bearer local-http-audio-test",
        &model_url,
    ])
    .await;
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["name"], shown.name);
    assert_eq!(body["config"], serde_json::to_value(&shown.config).unwrap());
    for (http, grpc) in body["layers"].as_array().unwrap().iter().zip(&shown.layers) {
        assert_eq!(http["filename"], grpc.filename);
        assert_eq!(http["digest"], grpc.digest);
        assert_eq!(http["media_type"], grpc.media_type);
        assert_eq!(http["size"], grpc.size);
        assert_eq!(
            grpc.size as u64,
            std::fs::metadata(assets.join("kokoro").join(&grpc.filename))
                .unwrap()
                .len()
        );
    }
    assert_eq!(body["layers"].as_array().unwrap().len(), shown.layers.len());
    let missing = models
        .show(authenticated(wire::ShowRequest {
            name: "kokoro:v2".into(),
        }))
        .await
        .unwrap_err();
    assert_eq!(missing.code(), tonic::Code::NotFound);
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
        .args(["-t", "45", "-c:a", "aac"])
        .arg(&long_audio)
        .status()
        .await
        .unwrap();
    assert!(status.success());
    if with_context {
        let endpoint = format!("{base_url}/v1/audio/transcriptions");
        let file = format!("file=@{}", long_audio.display());
        let response = curl([
            "-H",
            "Authorization: Bearer local-http-audio-test",
            "-F",
            &file,
            "-F",
            "speech_context=true",
            &endpoint,
        ])
        .await;
        let payload: serde_json::Value = serde_json::from_slice(&response).unwrap();
        assert!(
            normalize(payload["text"].as_str().unwrap())
                .matches(EXPECTED)
                .count()
                >= 2
        );
        assert_eq!(payload["speech_context"]["schema_version"], 2);
        assert_eq!(payload["speech_context"]["status"], "complete");
        let context = &payload["speech_context"];
        assert!(
            ["emotions", "vocal", "sounds"].iter().any(|track| {
                context[*track].as_array().is_some_and(|spans| {
                    spans
                        .iter()
                        .any(|span| span["end_ms"].as_u64().is_some_and(|end| end > 30_000))
                })
            }),
            "no context segment extends past the former 30-second limit"
        );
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
    let synthesize = curl([
        "-H",
        "Authorization: Bearer local-http-audio-test",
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
