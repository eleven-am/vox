#![cfg(target_os = "linux")]

use std::{env, path::PathBuf, process::Stdio, time::Duration};

use axum::http::StatusCode;
use tokio::{net::TcpListener, process::Command, sync::mpsc, time::timeout};
use tonic_reflection::pb::v1alpha::{
    server_reflection_client::ServerReflectionClient, server_reflection_request::MessageRequest,
    server_reflection_response::MessageResponse, ServerReflectionRequest,
};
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
const UPLOAD_BYTES: usize = 4 * 1024 * 1024;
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

async fn verify_trim_contract(base_url: &str, memory: &serde_json::Value) {
    let bearer = format!("Authorization: Bearer {KEY}");
    let idle = format!("{base_url}/v1/system/trim");
    let trimmed: serde_json::Value = serde_json::from_slice(
        &curl([
            "-H",
            &bearer,
            "-H",
            "Content-Type: application/json",
            "-d",
            r#"{"min_idle_seconds":30}"#,
            &idle,
        ])
        .await,
    )
    .unwrap();
    assert_eq!(trimmed["trimmed"], serde_json::json!([]));
    let workers = |payload: &serde_json::Value| {
        payload["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| {
                (
                    model["name"].as_str().unwrap().to_owned(),
                    model["loaded_at"].clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(workers(&trimmed["memory"]), workers(memory));
    assert!(trimmed["memory"]["models"]
        .as_array()
        .unwrap()
        .iter()
        .all(|model| model["is_trimmable"] == false));

    let nonresident = format!("{base_url}/v1/models/chatterbox/trim");
    let noop: serde_json::Value =
        serde_json::from_slice(&curl(["-H", &bearer, "-X", "POST", &nonresident]).await).unwrap();
    assert_eq!(noop, serde_json::json!({"status":"success"}));
    for (url, body, expected) in [
        (format!("{base_url}/v1/models/kokoro/trim"), "{}", "400"),
        (idle, r#"{"min_idle_seconds":"bad"}"#, "422"),
    ] {
        let response = Command::new("curl")
            .args([
                "-sS",
                "--max-time",
                "10",
                "-H",
                &bearer,
                "-H",
                "Content-Type: application/json",
                "-d",
                body,
                "-o",
                "/dev/null",
                "-w",
                "%{http_code}",
                &url,
            ])
            .output()
            .await
            .unwrap();
        assert!(response.status.success());
        assert_eq!(response.stdout, expected.as_bytes());
    }
}

async fn verify_pond_control(base_url: &str, session_id: &str) {
    let output = Command::new("python3").args(["-B", "-c", r#"
import json
import sys
from websockets.sync.client import connect

base, key, session_id = sys.argv[1:]
url = base.replace('http://', 'ws://', 1) + '/v1/socket'
topic = f'/rtc/{session_id}'
with connect(url, additional_headers={'Authorization': f'Bearer {key}'}, open_timeout=10) as socket:
    def request(action, event, payload, request_id):
        socket.send(json.dumps({
            'action': action, 'event': event, 'payload': payload,
            'requestId': request_id, 'channelName': topic,
        }))

    def receive(expected, predicate=lambda message: True):
        for _ in range(12):
            message = json.loads(socket.recv(timeout=5))
            event = message.get('event')
            assert event not in ('error', 'rtc.signaling_error'), message
            if event == expected and predicate(message):
                return message.get('payload') or {}
        raise AssertionError(f'Did not receive {expected}')

    receive('CONNECTION')
    request('JOIN_CHANNEL', 'join', {}, 'join')
    receive('ACKNOWLEDGE', lambda message: message.get('channelName') == topic)
    request('BROADCAST', 'session.update', {
        'session': {
            'stt_model': 'parakeet', 'input_audio_transcription.model': 'wrong-stt',
            'tts_model': 'kokoro', 'output_audio_generation': {'model': 'wrong-tts'},
            'voice': None, 'language': None, 'sample_rate': None,
            'turn_profile': 'browser_default', 'profile': 'ignored',
            'turn_detector': 'livekit', 'eou_model': 'ignored',
            'vad_backend': 'silero', 'vad': 'ignored',
            'turn_policy': {'allow_interrupt_while_speaking': False},
            'policy': {'vad_min_silence_ms': 800},
        },
    }, 'configure')
    session = receive('session.created')['session']
    assert session['stt_model'] == 'parakeet-stt:tdt-0.6b-v3', session
    assert session['tts_model'] == 'kokoro-tts:v1.0' and session['voice'] == 'af_heart', session
    assert session['turn_profile'] == 'browser_default' and session['turn_detector'] == 'smart-turn', session
    assert session['turn_policy']['allow_interrupt_while_speaking'] is False, session
    assert session['sample_rate'] == session['output_sample_rate'] == 48000, session
    assert session['output_audio_format'] == 'pcm16', session
    request('BROADCAST', 'rtc.close', {'reason': 'session_alias_fixture_done'}, 'close')
    assert receive('rtc.session.closed')['reason'] == 'session_alias_fixture_done'

topic = '/conversation/reply-alias-fixture'
with connect(url, additional_headers={'Authorization': f'Bearer {key}'}, open_timeout=10) as socket:
    receive('CONNECTION')
    request('JOIN_CHANNEL', 'join', {}, 'join')
    receive('ACKNOWLEDGE', lambda message: message.get('channelName') == topic)
    request('BROADCAST', 'session.update', {'stt_model': 'parakeet', 'tts_model': 'kokoro'}, 'configure')
    receive('session.created')

    request('BROADCAST', 'response.start', {
        'generation_id': 'ignored-root',
        'response': {'generation_id': ' first ', 'generationId': 'ignored-alias'},
    }, 'first')
    first = receive('response.created')
    assert first['generation_id'] == 'first', first
    assert first['output'] == {
        'model': 'kokoro-tts:v1.0', 'voice': 'af_heart', 'language': 'en', 'speed': 1.0, 'params': {},
    }, first

    request('BROADCAST', 'response.start', {
        'supersedes_generation_id': 'first',
        'response': {'generationId': 'second', 'supersedes_generation_id': 'ignored-nested'},
    }, 'second')
    cancelled = receive('response.cancelled')
    assert cancelled['response_id'] == first['response_id'] and cancelled['reason'] == 'superseded', cancelled
    assert cancelled['superseded_by_generation_id'] == 'second', cancelled
    second = receive('response.created')
    assert second['generation_id'] == 'second' and second['supersedes_generation_id'] == 'first', second

    request('BROADCAST', 'response.delta', {
        'generation_id': 'second', 'delta': '',
        'response': {'generation_id': None, 'text': 'This is the replacement.'},
    }, 'delta')
    request('BROADCAST', 'response.commit', {
        'generation_id': 'second', 'response': {'generation_id': None},
    }, 'commit')
    committed = receive('response.committed')
    assert committed['response_id'] == second['response_id'] and committed['generation_id'] == 'second', committed
    audio = receive('response.audio.delta')
    assert audio['response_id'] == second['response_id'] and audio['audio'], audio.keys()
"#, base_url, KEY, session_id]).kill_on_drop(true).output().await.unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

async fn verify_narration_socket(base_url: &str) {
    let output = Command::new("python3").args(["-B", "-c", r#"
import json
import subprocess
import sys
import time
from contextlib import ExitStack
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosedOK, InvalidStatus

url = sys.argv[1].replace("http://", "ws://", 1) + "/v1/audio/speech/stream"
try:
    with connect(url, open_timeout=10):
        raise AssertionError("Unauthenticated WebSocket was accepted")
except InvalidStatus as error:
    assert error.response.status_code == 401, error.response.status_code

headers = {"Authorization": f"Bearer {sys.argv[2]}"}
for model, message in (("kokoro:v2", "Model is not installed"), ("parakeet", "Requested model is not a TTS model")):
    with connect(url, additional_headers=headers, open_timeout=10) as socket:
        socket.send(json.dumps({"type":"config", "model":model}))
        assert json.loads(socket.recv(timeout=10)) == {"type":"error", "message":message}
config = '{"type":"config","voice":"af_heart"}'
with ExitStack() as active:
    sessions = []
    for _ in range(4):
        socket = active.enter_context(connect(url, additional_headers=headers, open_timeout=10))
        socket.send(config)
        assert json.loads(socket.recv(timeout=10))["type"] == "ready"
        sessions.append(socket)
    with connect(url, additional_headers=headers, open_timeout=10) as socket:
        socket.send(config)
        assert json.loads(socket.recv(timeout=10))["type"] == "error"
    sessions[0].close()
    deadline = time.monotonic() + 5
    while True:
        with connect(url, additional_headers=headers, open_timeout=10) as socket:
            socket.send(config)
            event = json.loads(socket.recv(timeout=10))
            if event["type"] == "ready":
                break
            assert event["type"] == "error" and time.monotonic() < deadline, event
        time.sleep(0.05)

for codec in ("pcm16", "opus", "mp3"):
    with connect(url, additional_headers=headers, open_timeout=10) as socket:
        socket.send(json.dumps({"type":"config", "voice":"af_heart", "chunk_chars":28, "response_format":codec}))
        ready = json.loads(socket.recv(timeout=10))
        assert ready == {"type":"ready", "model":"kokoro-tts:v1.0", "voice":"af_heart", "chunk_chars":28, "response_format":codec}, ready
        socket.send(b"not text")
        assert json.loads(socket.recv(timeout=10))["type"] == "error"
        socket.send('{"type":"unknown_dialog_command"}')
        error = json.loads(socket.recv(timeout=10))
        assert error["type"] == "error" and "unknown_dialog_command" in error["message"], error
        socket.send(json.dumps({"type":"text", "text":"Rain has stopped. "}))
        socket.send(json.dumps({"type":"text", "text":"Would you like some coffee?"}))
        socket.send('{"type":"end"}')
        start = json.loads(socket.recv(timeout=30))
        assert start == {"type":"audio_start", "sample_rate":24000, "response_format":codec}, start
        packets, progress = [], []
        while True:
            message = socket.recv(timeout=30)
            if isinstance(message, bytes):
                assert message
                packets.append(message)
                continue
            event = json.loads(message)
            if event["type"] == "progress":
                progress.append(event)
                continue
            assert event["type"] == "done" and event["response_format"] == codec, event
            assert event["audio_duration_ms"] > 0 and event["text_length"] == 44, event
            break
        assert len(progress) == 2 and packets, progress
        assert [p["chunks_completed"] for p in progress] == [1, 2], progress
        assert all(p["chunks_total"] == 2 and p["total_chars"] == 44 for p in progress), progress
        assert [p["completed_chars"] for p in progress] == [17, 44], progress
        audio = b"".join(packets)
        if codec == "pcm16":
            assert len(audio) % 2 == 0 and any(audio)
            assert len(audio) // 48 == event["audio_duration_ms"]
        elif codec == "opus":
            assert all(len(packet) <= 1275 and not packet.startswith(b"OggS") for packet in packets)
            assert 0 <= len(packets) * 20 - event["audio_duration_ms"] <= 20
        else:
            assert audio[0] == 0xff and audio[1] & 0xe0 == 0xe0, audio[:8]
        try:
            raise AssertionError(f'Unexpected message after done: {socket.recv(timeout=10)}')
        except ConnectionClosedOK as closed:
            assert closed.rcvd is not None and closed.rcvd.code == 1000, closed
            decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "pipe:1"], input=audio, capture_output=True, check=True)
            assert len(decoded.stdout) >= event["audio_duration_ms"] * 48
"#, base_url, KEY]).kill_on_drop(true).output().await.unwrap();
    assert!(
        output.status.success(),
        "Speech WebSocket failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

async fn verify_recording_socket(base_url: &str, fixture: &std::path::Path) {
    let output = Command::new("python3").args(["-B", "-c", r#"
import io
import json
import re
import subprocess
import sys
import wave
from contextlib import ExitStack
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosedOK, InvalidStatus

base, key, fixture, expected = sys.argv[1:]
url = base.replace('http://', 'ws://', 1) + '/v1/audio/transcriptions/stream'
try:
    with connect(url, open_timeout=10):
        raise AssertionError('Unauthenticated transcription stream was accepted')
except InvalidStatus as error:
    assert error.response.status_code == 401, error.response.status_code

headers = {'Authorization': f'Bearer {key}'}
for model, message in (('parakeet:unknown', 'Model is not installed'), ('kokoro', 'Requested model is not an STT model')):
    with connect(url, additional_headers=headers, open_timeout=10) as socket:
        socket.send(json.dumps({'type':'config', 'model':model}))
        assert json.loads(socket.recv(timeout=10)) == {'type':'error', 'message':message}
with ExitStack() as active:
    sessions = []
    for _ in range(2):
        socket = active.enter_context(connect(url, additional_headers=headers, open_timeout=10))
        socket.send('{"type":"config"}')
        assert json.loads(socket.recv(timeout=10))['type'] == 'ready'
        sessions.append(socket)
    with connect(url, additional_headers=headers, open_timeout=10) as socket:
        socket.send('{"type":"config"}')
        assert json.loads(socket.recv(timeout=10)) == {'type':'error', 'message':'Speech capacity is full'}
    for socket in sessions:
        socket.close()

pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', fixture, '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'])
chunk_ms = (len(pcm) + 31) // 32
assert 1000 <= chunk_ms <= 15000
pcm = pcm.ljust(chunk_ms * 32, b'\x00')

def wav(pcm):
    data = io.BytesIO()
    with wave.open(data, 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(pcm)
    return data.getvalue()

for codec in ('pcm16', 'wav'):
    with connect(url, additional_headers=headers, open_timeout=10) as socket:
        socket.send(json.dumps({'type':'config', 'input_format':codec, 'language':'en', 'chunk_ms':chunk_ms, 'overlap_ms':500, 'word_timestamps':True}))
        ready = json.loads(socket.recv(timeout=10))
        assert ready == {'type':'ready', 'model':'parakeet-stt:tdt-0.6b-v3', 'input_format':codec, 'sample_rate':16000, 'chunk_ms':chunk_ms, 'overlap_ms':500}, ready
        for frame in (pcm[:3200], pcm[3200:]):
            socket.send(frame if codec == 'pcm16' else wav(frame))
        socket.send('{"type":"end"}')
        progress = json.loads(socket.recv(timeout=30))
        assert progress == {'type':'progress', 'uploaded_ms':chunk_ms, 'processed_ms':chunk_ms - 500, 'chunks_completed':1}, progress
        while True:
            done = json.loads(socket.recv(timeout=30))
            if done['type'] != 'progress':
                break
        assert done['type'] == 'done' and done['language'] == 'en', done
        assert done['duration_ms'] == chunk_ms, done
        assert ' '.join(re.findall(r'[a-z0-9]+', done['text'].lower())) == expected, done
        words = [word for segment in done['segments'] for word in segment['words']]
        assert len(words) >= 10, done
        assert all(0 <= word['start_ms'] <= word['end_ms'] <= done['duration_ms'] for word in words), words
        assert all(left['end_ms'] <= right['start_ms'] for left, right in zip(words, words[1:])), words
        try:
            raise AssertionError(f'Unexpected message after done: {socket.recv(timeout=10)}')
        except ConnectionClosedOK as closed:
            assert closed.rcvd is not None and closed.rcvd.code == 1000, closed

with connect(url, additional_headers=headers, open_timeout=10) as socket:
    socket.send('{"type":"config","input_format":"wav"}')
    assert json.loads(socket.recv(timeout=10))['type'] == 'ready'
    socket.send(b'not a WAV container')
    assert json.loads(socket.recv(timeout=10))['type'] == 'error'
    try:
        raise AssertionError(f'Unexpected message after decode failure: {socket.recv(timeout=10)}')
    except ConnectionClosedOK as closed:
        assert closed.rcvd is not None and closed.rcvd.code == 1000, closed

with connect(url, additional_headers=headers, open_timeout=10) as socket:
    socket.send('{"type":"config"}')
    assert json.loads(socket.recv(timeout=10))['type'] == 'ready'
    socket.send(b'\x00')
    error = json.loads(socket.recv(timeout=10))
    assert error['type'] == 'error' and 'complete PCM16 samples' in error['message'], error
    try:
        raise AssertionError(f'Unexpected message after incomplete PCM: {socket.recv(timeout=10)}')
    except ConnectionClosedOK as closed:
        assert closed.rcvd is not None and closed.rcvd.code == 1000, closed
"#, base_url, KEY, fixture.to_str().unwrap(), EXPECTED]).kill_on_drop(true).output().await.unwrap();
    assert!(
        output.status.success(),
        "Recording WebSocket failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

async fn verify_realtime_socket(base_url: &str, fixture: &std::path::Path, with_context: bool) {
    let output = Command::new("python3").args(["-B", "-c", r#"
import json
import re
import subprocess
import sys
import time
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosedOK

base, key, fixture, expected, with_context = sys.argv[1:]
url = base.replace('http://', 'ws://', 1) + '/v1/audio/stream'
headers = {'Authorization': f'Bearer {key}'}
for model, message in (('parakeet:unknown', 'Model is not installed'), ('kokoro', 'Requested model is not an STT model')):
    with connect(url, additional_headers=headers, open_timeout=10) as socket:
        socket.send(json.dumps({'type':'config', 'model':model}))
        assert json.loads(socket.recv(timeout=10)) == {'type':'error', 'message':message}
pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', fixture, '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'])
with connect(url, additional_headers=headers, open_timeout=10) as socket:
    socket.send('{"type":"config","include_word_timestamps":true,"temperature":0.3,"speech_context":true,"partials":true,"partial_window_ms":750,"partial_stride_ms":500}')
    assert json.loads(socket.recv(timeout=10)) == {'type':'ready'}
    socket.send(b'\x00')
    error = json.loads(socket.recv(timeout=10))
    assert error['type'] == 'error' and 'complete PCM16' in error['message'], error
    two_utterances = pcm + bytes(16000 * 2 * 2) + pcm
    for offset in range(0, len(two_utterances), 640):
        socket.send(two_utterances[offset:offset+640])
        time.sleep(0.02)
    socket.send('{"type":"end"}')
    final = []
    partial = []
    while True:
        event = json.loads(socket.recv(timeout=30))
        if event['type'] == 'done':
            break
        assert event['type'] in ('speech_started', 'speech_stopped', 'transcript'), event
        if event['type'] == 'transcript':
            (partial if event['is_partial'] else final).append(event)
    assert partial and len(final) == 2, (partial, final)
    assert all(
        'speech_context' not in result and result['end_ms'] > result['start_ms'] >= 0
        and all(0 <= word['start_ms'] <= word['end_ms'] <= result['end_ms'] for word in result['words'])
        for result in partial if result.get('words')
    ), partial
    assert any(result.get('words') for result in partial), partial
    assert final[1]['start_ms'] >= final[0]['end_ms'], final
    for result in final:
        assert result['speech_context']['schema_version'] == 2, result
        if with_context == 'off':
            assert result['speech_context']['status'] == 'failed', result
        assert ' '.join(re.findall(r'[a-z0-9]+', result['text'].lower())) == expected, result
        assert result['segments'][0]['start_ms'] == 0, result
        assert result['segments'][0]['language'] == 'en' and result['segments'][0]['confidence'] is None, result
        assert result['words'] == [word for segment in result['segments'] for word in segment['words']], result
        assert result['words'] and all(0 <= word['start_ms'] <= word['end_ms'] <= result['audio_duration_ms'] for word in result['words'])
    try:
        raise AssertionError(f'Unexpected message after done: {socket.recv(timeout=10)}')
    except ConnectionClosedOK as closed:
        assert closed.rcvd is not None and closed.rcvd.code == 1000, closed
"#, base_url, KEY, fixture.to_str().unwrap(), EXPECTED, if with_context { "on" } else { "off" }]).kill_on_drop(true).output().await.unwrap();
    assert!(
        output.status.success(),
        "Realtime WebSocket failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

async fn verify_audio_rpcs(
    address: &str,
    fixture: &std::path::Path,
    with_context: bool,
    with_annotation: bool,
) {
    let mut stt = TranscriptionServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let too_large = || wire::TranscribeRequest {
        audio: vec![0; UPLOAD_BYTES + 1],
        ..Default::default()
    };
    assert_eq!(
        stt.transcribe(too_large()).await.unwrap_err().code(),
        tonic::Code::Unauthenticated
    );
    assert_eq!(
        stt.transcribe(authenticated(too_large()))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::InvalidArgument
    );
    for _ in 0..2 {
        let transport_reject = wire::TranscribeRequest {
            audio: vec![0; UPLOAD_BYTES + 128 * 1024],
            ..Default::default()
        };
        assert_eq!(
            stt.transcribe(authenticated(transport_reject))
                .await
                .unwrap_err()
                .code(),
            tonic::Code::OutOfRange
        );
    }
    let audio = tokio::fs::read(fixture).await.unwrap();
    for (model, expected) in [
        ("parakeet-stt:unknown", tonic::Code::NotFound),
        ("kokoro", tonic::Code::InvalidArgument),
    ] {
        let error = stt
            .transcribe(authenticated(wire::TranscribeRequest {
                audio: audio.clone(),
                model: model.into(),
                ..Default::default()
            }))
            .await
            .unwrap_err();
        assert_eq!(error.code(), expected, "{model}: {error}");
    }
    let transcript = stt
        .transcribe(authenticated(wire::TranscribeRequest {
            audio,
            language: "en".into(),
            model: "parakeet".into(),
            format_hint: "wav".into(),
            temperature: 0.3,
            word_timestamps: true,
            speech_context: with_context,
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(normalize(&transcript.text), EXPECTED);
    assert!(transcript.duration_ms > 0);
    assert!(!transcript.segments.is_empty());
    assert_eq!(transcript.language, "en");
    let words: Vec<_> = transcript
        .segments
        .iter()
        .flat_map(|segment| &segment.words)
        .collect();
    let aligned = words
        .iter()
        .map(|word| word.word.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(normalize(&aligned), EXPECTED);
    assert!(words.iter().all(|word| word.start_ms >= 0
        && word.end_ms >= word.start_ms
        && word.end_ms <= transcript.duration_ms));
    assert!(words
        .windows(2)
        .all(|pair| pair[0].end_ms <= pair[1].start_ms));
    assert!(words.iter().any(|word| word.end_ms > word.start_ms));
    if with_annotation {
        assert!(transcript
            .topics
            .iter()
            .any(|topic| topic.contains("country")));
    } else {
        assert!(transcript.topics.is_empty());
        assert!(transcript.entities.is_empty());
    }
    if with_context {
        assert_complete_context(transcript.speech_context);
    } else {
        assert!(transcript.speech_context.is_none());
    }
    let annotation = stt
        .annotate(authenticated(wire::AnnotateRequest {
            text: "Paris is in France. Email me at contact@example.com.".into(),
            language: "en".into(),
        }))
        .await;
    if with_annotation {
        let annotation = annotation.unwrap().into_inner();
        assert!(annotation
            .entities
            .iter()
            .any(|entity| entity.r#type == "LOCATION" && entity.text == "Paris"));
        assert!(annotation
            .entities
            .iter()
            .any(|entity| entity.r#type == "EMAIL" && entity.text == "contact@example.com"));
    } else {
        assert_eq!(annotation.unwrap_err().code(), tonic::Code::Unavailable);
    }

    let mut tts = SynthesisServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    for (model, expected) in [
        ("kokoro:v2", tonic::Code::NotFound),
        ("chatterbox", tonic::Code::NotFound),
        ("parakeet", tonic::Code::InvalidArgument),
    ] {
        let result = tts
            .synthesize(authenticated(wire::SynthesizeRequest {
                input: "Hello.".into(),
                model: model.into(),
                ..Default::default()
            }))
            .await;
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("Invalid synthesis model was accepted: {model}"),
        };
        assert_eq!(error.code(), expected, "{model}: {error}");
        let error = tts
            .list_voices(authenticated(wire::ListVoicesRequest {
                model: model.into(),
            }))
            .await
            .unwrap_err();
        assert_eq!(error.code(), expected, "{model}: {error}");
    }
    for (filter, expected_model) in [("kokoro-tts:v1.0", ""), ("", "kokoro-tts:v1.0")] {
        let response = tts
            .list_voices(authenticated(wire::ListVoicesRequest {
                model: filter.into(),
            }))
            .await
            .unwrap()
            .into_inner();
        let preset = response
            .voices
            .iter()
            .find(|voice| voice.id == "af_heart")
            .expect("af_heart missing from gRPC voice discovery");
        assert_eq!(preset.model, expected_model);
        assert!(!preset.is_cloned);
    }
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

async fn verify_conversation_model_errors(address: &str) {
    let mut client = ConversationServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    for (stt, tts, expected) in [
        ("parakeet:unknown", "kokoro", tonic::Code::NotFound),
        ("kokoro", "kokoro", tonic::Code::InvalidArgument),
        ("parakeet", "chatterbox", tonic::Code::NotFound),
        ("parakeet", "parakeet", tonic::Code::InvalidArgument),
    ] {
        let frame = wire::ConverseClientMessage {
            msg: Some(Client::SessionUpdate(wire::ConversationSessionUpdate {
                stt_model: stt.into(),
                tts_model: tts.into(),
                ..Default::default()
            })),
        };
        let result = client
            .converse(authenticated(tokio_stream::iter([frame])))
            .await;
        let error = match result {
            Ok(response) => response.into_inner().message().await.unwrap_err(),
            Err(error) => error,
        };
        assert_eq!(error.code(), expected, "{stt}, {tts}: {error}");
    }

    use wire::rtc_control_client_message::Msg as RtcInput;
    use wire::rtc_control_server_message::Msg as RtcOutput;
    let mut rtc = wire::rtc_service_client::RtcServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let session = rtc
        .create_session(authenticated(wire::RtcCreateSessionRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (sender, receiver) = mpsc::channel(2);
    for msg in [
        RtcInput::Attach(wire::RtcControlAttach {
            session_id: session.session_id,
        }),
        RtcInput::SessionUpdate(wire::ConversationSessionUpdate {
            tts_model: "chatterbox".into(),
            ..Default::default()
        }),
    ] {
        sender
            .send(wire::RtcControlClientMessage { msg: Some(msg) })
            .await
            .unwrap();
    }
    let mut events = rtc
        .control(authenticated(tokio_stream::wrappers::ReceiverStream::new(
            receiver,
        )))
        .await
        .unwrap()
        .into_inner();
    assert!(matches!(
        events.message().await.unwrap().unwrap().msg,
        Some(RtcOutput::Attached(_))
    ));
    assert!(matches!(events.message().await.unwrap().unwrap().msg,
        Some(RtcOutput::Conversation(wire::ConverseServerMessage {
            msg: Some(wire::converse_server_message::Msg::Error(error)),
        })) if error.recoverable && error.code == "command_invalid" && error.message == "Model is not installed"));
    sender
        .send(wire::RtcControlClientMessage {
            msg: Some(RtcInput::SessionUpdate(
                wire::ConversationSessionUpdate::default(),
            )),
        })
        .await
        .unwrap();
    assert!(matches!(
        events.message().await.unwrap().unwrap().msg,
        Some(RtcOutput::Conversation(wire::ConverseServerMessage {
            msg: Some(wire::converse_server_message::Msg::SessionCreated(_)),
        }))
    ));
}

async fn verify_realtime_stt(address: &str, pcm: &[u8], with_context: bool, with_annotation: bool) {
    use wire::stream_input::Msg as Input;
    use wire::stream_output::Msg as Output;

    let mut client = StreamingServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    for (model, expected) in [
        ("parakeet:unknown", "Model is not installed"),
        ("kokoro", "Requested model is not an STT model"),
    ] {
        let frame = wire::StreamInput {
            msg: Some(Input::Config(wire::StreamConfig {
                model: model.into(),
                ..Default::default()
            })),
        };
        let mut output = client
            .stream_transcribe(authenticated(tokio_stream::iter([frame])))
            .await
            .unwrap()
            .into_inner();
        assert!(
            matches!(output.message().await.unwrap().unwrap().msg, Some(Output::Error(error)) if error.message == expected)
        );
        assert!(output.message().await.unwrap().is_none());
    }
    verify_realtime_input(address, pcm, with_context, with_annotation, false).await;
    verify_realtime_input(address, pcm, false, with_annotation, true).await;
}

async fn verify_grpc_discovery(address: &str) {
    let channel = tonic::transport::Channel::from_shared(address.to_owned())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut discovery = ServerReflectionClient::new(channel);
    let request = ServerReflectionRequest {
        message_request: Some(MessageRequest::ListServices(String::new())),
        ..Default::default()
    };
    let mut stream = discovery
        .server_reflection_info(tokio_stream::iter([request]))
        .await
        .unwrap()
        .into_inner();
    let Some(MessageResponse::ListServicesResponse(list)) =
        stream.message().await.unwrap().unwrap().message_response
    else {
        panic!("no service list from the authenticated Vox server");
    };
    assert!(list
        .service
        .iter()
        .any(|entry| entry.name == "vox.RtcService"));

    let mut rtc = wire::rtc_service_client::RtcServiceClient::connect(address.to_owned())
        .await
        .unwrap();
    let request = wire::RtcCreateSessionRequest::default();
    assert_eq!(
        rtc.create_session(request.clone())
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Unauthenticated
    );
    let rtc_session = rtc
        .create_session(authenticated(request))
        .await
        .unwrap()
        .into_inner();
    assert!(!rtc_session.session_id.is_empty());
}

async fn verify_http_discovery(address: &str) {
    let url = format!("{address}/openapi.json");
    let denied = Command::new("curl")
        .args([
            "-sS",
            "--max-time",
            "10",
            "-w",
            "%{http_code}",
            "-o",
            "/dev/null",
            &url,
        ])
        .output()
        .await
        .unwrap();
    assert!(denied.status.success());
    assert_eq!(denied.stdout, b"401");
    let bearer = format!("Authorization: Bearer {KEY}");
    let document: serde_json::Value =
        serde_json::from_slice(&curl(["-H", &bearer, &url]).await).unwrap();
    assert_eq!(document["openapi"], "3.1.0");
    assert!(document["paths"]["/v1/rtc/sessions"]["post"].is_object());
}

async fn verify_http_model_errors(address: &str, fixture: &std::path::Path) {
    let script = r#"
import json
import subprocess
import sys

address, key, fixture = sys.argv[1:]

def assert_error(path, expected, *args):
    result = subprocess.check_output([
        'curl', '-sS', '--max-time', '10', '-H', f'Authorization: Bearer {key}',
        '-w', '\n%{http_code}', *args, f'{address}/v1/audio/{path}',
    ])
    body, status = result.rsplit(b'\n', 1)
    assert int(status) == expected, (path, status, body)
    assert isinstance(json.loads(body)['detail'], str), body

for model, status in (('parakeet-stt:unknown', 404), ('kokoro', 400)):
    assert_error('transcriptions', status, '-F', f'file=@{fixture}', '-F', f'model={model}')
for model, status in (('kokoro:v2', 404), ('chatterbox', 404), ('parakeet', 400)):
    assert_error('speech', status, '-H', 'Content-Type: application/json',
                 '-d', json.dumps({'input': 'Hello.', 'model': model}))
    assert_error('voices', status, '--get', '--data-urlencode', f'model={model}')
"#;
    let result = Command::new("python3")
        .args(["-B", "-c", script, address, KEY, fixture.to_str().unwrap()])
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

async fn verify_realtime_input(
    address: &str,
    pcm: &[u8],
    with_context: bool,
    with_annotation: bool,
    mixed: bool,
) {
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
                include_word_timestamps: true,
                speech_context: with_context,
                temperature: 0.3,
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
        sender
            .send(wire::StreamInput {
                msg: Some(Input::Audio(wire::AudioFrame {
                    pcm16: vec![0],
                    sample_rate: 16_000,
                })),
            })
            .await
            .unwrap();
        let packet_bytes = if mixed { 32_000 } else { 640 };
        for (index, packet) in pcm.chunks(packet_bytes).enumerate() {
            let frame = realtime_fixture_frame(packet, mixed.then_some(index % 3));
            sender
                .send(wire::StreamInput { msg: Some(frame) })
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
        let mut frame_errors = 0;
        while let Some(event) = output.message().await.unwrap() {
            match event.msg.unwrap() {
                Output::Transcript(result) => {
                    assert!(!result.is_partial);
                    if with_annotation {
                        assert!(
                            result.topics.iter().any(|topic| topic.contains("country")),
                            "missing streaming topics: {:?}",
                            result.topics
                        );
                    } else {
                        assert!(result.entities.is_empty() && result.topics.is_empty());
                    }
                    assert!(result.end_ms > result.start_ms);
                    assert!(!result.words.is_empty() && !result.segments.is_empty());
                    assert_eq!(result.segments[0].start_ms, 0);
                    assert!(result.words.iter().all(|word| word.start_ms >= 0
                        && word.end_ms >= word.start_ms
                        && word.end_ms <= result.audio_duration_ms as i32));
                    if with_context {
                        assert_complete_context(result.speech_context);
                    } else {
                        assert!(result.speech_context.is_none());
                    }
                    transcripts.push(result.text);
                }
                Output::Error(error) => {
                    assert!(
                        error.message.contains("complete PCM16"),
                        "{}",
                        error.message
                    );
                    frame_errors += 1;
                }
                _ => (),
            }
        }
        assert_eq!(frame_errors, 1);
        assert_eq!(transcripts.len(), 1);
        assert_eq!(normalize(&transcripts.join(" ")), EXPECTED);
    };
    tokio::join!(feed, receive);
}

fn realtime_fixture_frame(packet: &[u8], mixed: Option<usize>) -> wire::stream_input::Msg {
    use wire::stream_input::Msg;
    match mixed {
        Some(0) => {
            let mut wav = std::io::Cursor::new(Vec::new());
            let mut writer = hound::WavWriter::new(
                &mut wav,
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 16_000,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                },
            )
            .unwrap();
            for sample in packet.chunks_exact(2) {
                writer
                    .write_sample(i16::from_le_bytes([sample[0], sample[1]]))
                    .unwrap();
            }
            writer.finalize().unwrap();
            Msg::EncodedAudio(wire::EncodedAudioFrame {
                data: wav.into_inner(),
                format: "wav".into(),
            })
        }
        Some(1) => Msg::Audio(wire::AudioFrame {
            pcm16: packet
                .chunks_exact(2)
                .flat_map(|sample| {
                    [
                        sample[0], sample[1], sample[0], sample[1], sample[0], sample[1],
                    ]
                })
                .collect(),
            sample_rate: 48_000,
        }),
        _ => Msg::Audio(wire::AudioFrame {
            pcm16: packet.to_vec(),
            sample_rate: 16_000,
        }),
    }
}

async fn wait_for_audio_capacity(engine: &vox::Vox) {
    timeout(Duration::from_secs(5), async {
        loop {
            let stt = engine.stt.load();
            let tts = engine.kokoro().load();
            if stt.live_sessions == 0
                && stt.recordings == 0
                && stt.spoken_prefixes == 0
                && stt.pending_windows == 0
                && stt.decoding_samples == 0
                && tts.replies == 0
                && tts.articles == 0
                && tts.gpu.pending_jobs == 0
                && tts.gpu.running_units == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "audio capacity was not released: STT {:?}, TTS {:?}",
            engine.stt.load(),
            engine.kokoro().load(),
        )
    });
}

struct LiveCall {
    sender: mpsc::Sender<wire::ConverseClientMessage>,
    reply: tonic::Streaming<wire::ConverseServerMessage>,
    with_context: bool,
}

impl LiveCall {
    async fn open(address: String, with_context: bool) -> Self {
        let mut client = ConversationServiceClient::connect(address).await.unwrap();
        let (sender, receiver) = mpsc::channel(2);
        sender
            .send(wire::ConverseClientMessage {
                msg: Some(Client::SessionUpdate(wire::ConversationSessionUpdate {
                    stt_model: "parakeet".into(),
                    tts_model: "kokoro".into(),
                    language: "en-gb".into(),
                    voice: "bf_emma".into(),
                    sample_rate: 16_000,
                    turn_previews: true,
                    speech_context: with_context,
                    include_word_timestamps: true,
                    ..Default::default()
                })),
            })
            .await
            .unwrap();
        let request = authenticated(tokio_stream::wrappers::ReceiverStream::new(receiver));
        let mut reply = client.converse(request).await.unwrap().into_inner();
        let event = reply.message().await.unwrap().unwrap();
        assert!(
            matches!(event.msg, Some(Server::SessionCreated(event)) if event.turn_previews
            && event.stt_model == "parakeet-stt:tdt-0.6b-v3" && event.tts_model == "kokoro-tts:v1.0"
            && event.language == "en-gb")
        );
        Self {
            sender,
            reply,
            with_context,
        }
    }

    async fn final_transcript(&mut self, pcm: &[u8], require_annotation: bool) {
        let Self {
            sender,
            reply,
            with_context,
        } = self;
        let with_context = *with_context;
        let send_audio = async {
            let trailing = vec![0; 16_000 * 2 * 5];
            let mut clock = tokio::time::interval(Duration::from_millis(20));
            for packet in pcm.chunks(640).chain(trailing.chunks(640)) {
                clock.tick().await;
                send(
                    sender,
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
                        assert_eq!(event.language, "en-gb");
                        if require_annotation {
                            assert!(
                                event.topics.iter().any(|topic| topic.contains("country")),
                                "missing live topics: {:?}",
                                event.topics
                            );
                        }
                        let aligned = event
                            .words
                            .iter()
                            .map(|word| word.word.as_str())
                            .collect::<Vec<_>>()
                            .join(" ");
                        assert_eq!(normalize(&aligned), EXPECTED);
                        assert!(event.words.iter().all(|word| {
                            i64::from(word.start_ms) >= i64::from(event.start_ms)
                                && word.end_ms >= word.start_ms
                                && i64::from(word.end_ms) <= i64::from(event.end_ms)
                        }));
                        assert!(event
                            .words
                            .windows(2)
                            .all(|pair| pair[0].end_ms <= pair[1].start_ms));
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
    }

    async fn exchange(&mut self, pcm: &[u8]) {
        self.final_transcript(pcm, false).await;
        let Self { sender, reply, .. } = self;
        let generation_id = "http-overlap".to_owned();
        send(
            sender,
            Client::ResponseStart(wire::ConversationResponseStart {
                generation_id: generation_id.clone(),
                output: Some(wire::ConversationResponseOutput {
                    model: Some("kokoro".into()),
                    voice: Some("af_heart".into()),
                    language: Some("en-us".into()),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        )
        .await;
        send(
            sender,
            Client::ResponseDelta(wire::ConversationResponseDelta {
                generation_id: generation_id.clone(),
                delta: "This reply came through the live gRPC listener!".into(),
                ..Default::default()
            }),
        )
        .await;
        let invalid_replacements = [
            ("missing-replacement", "kokoro:v2", "Model is not installed"),
            (
                "wrong-kind-replacement",
                "parakeet",
                "Requested model is not a TTS model",
            ),
        ];
        let mut response_id = None;
        let mut received_audio = false;
        let mut rejected = 0;
        let mut continued_audio = false;
        loop {
            match reply.message().await.unwrap().unwrap().msg.unwrap() {
                Server::ResponseCreated(event) => {
                    assert_eq!(event.generation_id, generation_id);
                    let output = event
                        .output
                        .as_ref()
                        .expect("missing effective response output");
                    assert_eq!(output.model.as_deref(), Some("kokoro-tts:v1.0"));
                    assert_eq!(output.voice.as_deref(), Some("af_heart"));
                    assert_eq!(output.language.as_deref(), Some("en-us"));
                    assert!(output
                        .params
                        .as_ref()
                        .is_some_and(|params| params.fields.is_empty()));
                    assert!(!event.response_id.is_empty());
                    assert!(response_id.replace(event.response_id).is_none());
                }
                Server::AudioDelta(event) => {
                    assert_eq!(response_id.as_deref(), Some(event.response_id.as_str()));
                    assert_eq!(event.sample_rate, 16_000);
                    assert!(event.audio.len() >= 2 && event.audio.len() % 2 == 0);
                    continued_audio |= rejected == invalid_replacements.len()
                        && event.audio.iter().any(|&byte| byte != 0);
                    if !received_audio && event.audio.iter().any(|&byte| byte != 0) {
                        received_audio = true;
                        for (replacement, model, _) in invalid_replacements {
                            send(
                                sender,
                                Client::ResponseStart(wire::ConversationResponseStart {
                                    generation_id: replacement.into(),
                                    supersedes_generation_id: generation_id.clone(),
                                    output: Some(wire::ConversationResponseOutput {
                                        model: Some(model.into()),
                                        ..Default::default()
                                    }),
                                    ..Default::default()
                                }),
                            )
                            .await;
                        }
                    }
                }
                Server::ResponseDone(event) => {
                    assert_eq!(event.generation_id, generation_id);
                    assert_eq!(response_id.as_deref(), Some(event.response_id.as_str()));
                    assert!(received_audio, "completed reply contained no audible PCM");
                    assert_eq!(rejected, invalid_replacements.len());
                    assert!(
                        continued_audio,
                        "active reply did not produce audio after both rejections"
                    );
                    break;
                }
                Server::TranscriptDone(_) => panic!("duplicate final in mixed-load conversation"),
                Server::AudioClear(_) => {
                    panic!("reply was cleared after a single verified user turn")
                }
                Server::ResponseCancelled(event) => {
                    panic!("mixed-load reply cancelled: {}", event.reason)
                }
                Server::Error(error) => {
                    let &(generation, _, message) =
                        invalid_replacements.get(rejected).unwrap_or_else(|| {
                            panic!("unexpected conversation error: {}", error.message)
                        });
                    assert!(error.recoverable);
                    assert_eq!(error.code, "command_invalid");
                    assert_eq!(error.generation_id, generation);
                    assert_eq!(error.message, message);
                    rejected += 1;
                    if rejected == invalid_replacements.len() {
                        send(
                            sender,
                            Client::ResponseDelta(wire::ConversationResponseDelta {
                                generation_id: generation_id.clone(),
                                delta: " The original reply is still active.".into(),
                                ..Default::default()
                            }),
                        )
                        .await;
                        send(
                            sender,
                            Client::ResponseCommit(wire::ConversationResponseCommit {
                                generation_id: generation_id.clone(),
                            }),
                        )
                        .await;
                    }
                }
                _ => (),
            }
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

async fn sdk_transcribe(
    base_url: &str,
    recording: &std::path::Path,
    with_annotation: bool,
) -> Vec<u8> {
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
with open(sys.argv[3], "rb") as audio:
    verbose = client.audio.transcriptions.create(
        file=audio, model="parakeet-stt:tdt-0.6b-v3", language="en",
        response_format="verbose_json", timestamp_granularities=["word", "segment"], temperature=0.3,
    )
assert verbose.text == result.text and verbose.language == "en"
assert verbose.segments and verbose.words
assert all(0 <= word.start <= word.end <= verbose.duration for word in verbose.words)
assert any(word.end > word.start for word in verbose.words)
assert all(left.end <= right.start for left, right in zip(verbose.words, verbose.words[1:]))
assert " ".join(word.word for word in verbose.words) == verbose.text
extras = verbose.model_extra or {}
if sys.argv[4] == "annotation":
    assert any("country" in topic for topic in extras.get("topics", [])), extras
else:
    assert "topics" not in extras and "entities" not in extras, extras
print(result.model_dump_json(exclude_unset=True))
"#,
            &sdk_url,
            KEY,
        ])
        .arg(recording)
        .arg(if with_annotation { "annotation" } else { "no-annotation" })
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
