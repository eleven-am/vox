#![cfg(target_os = "linux")]

use std::{
    path::{Path, PathBuf},
    process::Output,
    sync::Arc,
    time::Duration,
};

use serde_json::Value;
use tokio::{net::TcpListener, process::Command, sync::mpsc, task::JoinHandle, time::timeout};
use tokio_stream::wrappers::ReceiverStream;
use vox::grpc::wire::{
    self, conversation_service_client::ConversationServiceClient,
    converse_client_message::Msg as Client, converse_server_message::Msg as Server,
    synthesis_service_client::SynthesisServiceClient,
};
use vox::{ChatterboxVoice, Vox};
use vox_tts::{read_reference_wav, CHATTERBOX_MODEL};

const KEY: &str = "Authorization: Bearer local-voices-acceptance";
const WAV_TEXT: &str = "The rain has finally stopped. Want to grab a coffee?";

#[tokio::test]
#[ignore = "requires bundled CUDA assets and two consented reference WAVs on an isolated GPU"]
async fn chatterbox_voices_persist_and_resolve_across_http_and_live_grpc() {
    let assets = PathBuf::from(required_env("VOX_HTTP_TEST_ASSETS"));
    let paths = [
        PathBuf::from(required_env("VOX_VOICE_TEST_REFERENCE_A")),
        PathBuf::from(required_env("VOX_VOICE_TEST_REFERENCE_B")),
    ];
    assert_ne!(
        std::fs::read(&paths[0]).unwrap(),
        std::fs::read(&paths[1]).unwrap()
    );
    let private = tempfile::tempdir().unwrap();
    let storage = private.path().join("voices");
    let snapshot = private.path().join("python-voices");
    let legacy_id = "a123b456";
    let source = snapshot.join(legacy_id);
    tokio::fs::create_dir_all(&source).await.unwrap();
    tokio::fs::write(
        source.join("metadata.json"),
        serde_json::to_vec(&serde_json::json!({
            "id": legacy_id, "name": "Imported voice", "language": "en-gb", "gender": "female",
            "description": "Custom cloned voice", "created_at": 1760000000
        }))
        .unwrap(),
    )
    .await
    .unwrap();
    let original_reference = tokio::fs::read(&paths[0]).await.unwrap();
    tokio::fs::write(source.join("reference.wav"), &original_reference)
        .await
        .unwrap();
    assert_eq!(
        vox::import_python_voices(&snapshot, &storage, true)
            .await
            .unwrap(),
        1
    );
    let server = ServerInstance::start(&assets, &storage, &paths[0]).await;
    let models = curl(&format!("{}/models", server.http), true, &[]).await;
    assert_eq!(models.code, 200);
    let models: Value = serde_json::from_slice(&models.body).unwrap();
    let names = models["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| model["name"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "parakeet-stt:tdt-0.6b-v3",
            "kokoro-tts:v1.0",
            CHATTERBOX_MODEL
        ]
    );
    let presets = curl(
        &format!("{}/audio/voices?model=kokoro-tts:v1.0", server.http),
        true,
        &[],
    )
    .await;
    assert_eq!(presets.code, 200);
    let presets: Value = serde_json::from_slice(&presets.body).unwrap();
    assert!(presets["voices"]
        .as_array()
        .unwrap()
        .iter()
        .any(|entry| entry["id"] == "af_heart"));
    for (with_key, consent, expected) in [(false, true, 401), (true, false, 400)] {
        let response = register(&server.http, &paths[0], "Not saved", with_key, consent).await;
        assert_eq!(response.code, expected);
    }
    let first = create(&server.http, &paths[0], "First").await;
    let encoded = private.path().join("encoded-reference.flac");
    assert!(Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&paths[1])
        .args(["-c:a", "flac"])
        .arg(&encoded)
        .status()
        .await
        .unwrap()
        .success());
    let audio_field = format!("audio_sample=@{};type=audio/flac", encoded.display());
    let second = curl(
        &format!("{}/audio/voices", server.http),
        true,
        &[
            "-F",
            "name=Second",
            "-F",
            &audio_field,
            "-F",
            "consent_attested=true",
            "-F",
            "language=en-gb",
            "-F",
            "gender=female",
            "-F",
            "reference_text=An authorized test sample.",
        ],
    )
    .await;
    assert_eq!(second.code, 200);
    let created: Value = serde_json::from_slice(&second.body).unwrap();
    assert_eq!(created["language"], "en-gb");
    assert_eq!(created["gender"], "female");
    let second = created["id"].as_str().unwrap().to_owned();
    assert_ne!(first, second);
    server.stop().await;

    let server = ServerInstance::start(&assets, &storage, &paths[0]).await;
    let listing = curl(
        &format!("{}/audio/voices?model={CHATTERBOX_MODEL}", server.http),
        true,
        &[],
    )
    .await;
    assert_eq!(listing.code, 200);
    let listing: Value = serde_json::from_slice(&listing.body).unwrap();
    let listed = listing["voices"].as_array().unwrap();
    assert_eq!(listed.len(), 4);
    assert!(listed.iter().all(|voice| voice.get("model").is_none()
        && voice.get("gender").is_some()
        && voice.get("description").is_some()
        && voice.get("created_at").is_none()));
    assert!(listed.iter().any(|entry| entry["id"] == "configured"));
    let imported = listed
        .iter()
        .find(|entry| entry["id"] == legacy_id)
        .unwrap();
    assert_eq!(imported["language"], "en-gb");
    assert_eq!(imported["gender"], "female");
    assert_eq!(imported["description"], "Custom cloned voice");
    let imported_reference = curl(
        &format!("{}/audio/voices/{legacy_id}/reference", server.http),
        true,
        &[],
    )
    .await;
    assert_wav(&imported_reference);
    assert_eq!(imported_reference.body, original_reference);
    let download = format!("{}/audio/voices/{first}/reference", server.http);
    assert_eq!(curl(&download, false, &[]).await.code, 401);
    let saved = curl(&download, true, &[]).await;
    assert_wav(&saved);
    assert_eq!(saved.body, tokio::fs::read(&paths[0]).await.unwrap());
    let encoded_reference = curl(
        &format!("{}/audio/voices/{second}/reference", server.http),
        true,
        &[],
    )
    .await;
    assert_wav(&encoded_reference);
    for id in [&first, &second] {
        assert!(listed
            .iter()
            .any(|entry| entry["id"] == id.as_str() && entry.get("wav").is_none()));
    }

    let first_http = speech(
        &server.http,
        CHATTERBOX_MODEL,
        serde_json::json!({"id": first}),
    )
    .await;
    let second_http = speech(
        &server.http,
        CHATTERBOX_MODEL,
        serde_json::json!({"id": second}),
    )
    .await;
    assert_wav(&first_http);
    assert_wav(&second_http);
    assert_ne!(first_http.body, second_http.body);
    let unload_url = format!("{}/models/unload_idle", server.http);
    let unload = curl(&unload_url, true, &["-X", "POST"]).await;
    assert_eq!(unload.code, 200);
    let unloaded: Value = serde_json::from_slice(&unload.body).unwrap();
    assert_eq!(unloaded["unloaded"], serde_json::json!([CHATTERBOX_MODEL]));
    assert_eq!(unloaded["memory"]["idle_trim_seconds"], 0);
    assert!(!unloaded["memory"]["models"]
        .as_array()
        .unwrap()
        .iter()
        .any(|model| model["name"] == "chatterbox-tts-turbo"));
    let slower = speech_at_speed(
        &server.http,
        CHATTERBOX_MODEL,
        serde_json::json!({"id": first}),
        0.5,
    )
    .await;
    assert_wav(&slower);
    assert!(slower.body.len() > first_http.body.len() * 3 / 2);
    let without_chatterbox = speech(&server.http, "", serde_json::json!({"id": &first})).await;
    assert_eq!(without_chatterbox.code, 400);
    assert_wav(
        &speech(
            &server.http,
            CHATTERBOX_MODEL,
            serde_json::json!("configured"),
        )
        .await,
    );
    assert_wav(
        &speech(
            &server.http,
            "kokoro-tts:v1.0",
            serde_json::json!("af_heart"),
        )
        .await,
    );

    let mut call = LiveCall::open(server.grpc.clone(), &first).await;
    let first_audio = call.render("one", None).await.unwrap();
    let audio = call.render("two", Some(second.clone())).await.unwrap();
    let imported_audio = call
        .render("imported", Some(legacy_id.into()))
        .await
        .unwrap();
    assert!(!first_audio.is_empty() && !audio.is_empty());
    assert!(!imported_audio.is_empty());
    assert_ne!(first_audio, audio);

    verify_grpc_voice_deletion(&server, &assets, &first).await;
    assert_eq!(curl(&download, true, &[]).await.code, 404);
    let rejected = speech(
        &server.http,
        CHATTERBOX_MODEL,
        serde_json::json!({"id": &first}),
    )
    .await;
    assert_eq!(rejected.code, 400);
    assert_eq!(
        call.render("deleted", None).await.unwrap_err(),
        "command_invalid"
    );
    let deleted = curl(
        &format!("{}/audio/voices/{second}", server.http),
        true,
        &["-X", "DELETE"],
    )
    .await;
    assert_eq!(deleted.code, 200);
    let deleted: Value = serde_json::from_slice(&deleted.body).unwrap();
    assert_eq!(deleted, serde_json::json!({"id": second, "deleted": true}));
    drop(call);
    server.stop().await;
}

async fn verify_grpc_voice_deletion(server: &ServerInstance, assets: &Path, id: &str) {
    let grpc = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", grpc.local_addr().unwrap());
    let turn = vox_stt::SmartTurn::load(&assets.join("smart-turn.onnx")).unwrap();
    let keyless = tokio::spawn(vox::grpc::serve_listener(
        server.vox.clone(),
        turn,
        grpc,
        None,
    ));
    let mut unconfigured = SynthesisServiceClient::connect(address).await.unwrap();
    let request = wire::DeleteVoiceRequest { id: id.into() };
    let rejected = unconfigured.delete_voice(request.clone()).await;
    keyless.abort();
    let _ = keyless.await;
    assert_eq!(rejected.unwrap_err().code(), tonic::Code::Unavailable);

    let mut keyed = SynthesisServiceClient::connect(server.grpc.clone())
        .await
        .unwrap();
    assert_eq!(
        keyed
            .delete_voice(request.clone())
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Unauthenticated
    );
    let with_key = |request| {
        let mut request = tonic::Request::new(request);
        request.metadata_mut().insert(
            "authorization",
            KEY.split_once(": ").unwrap().1.parse().unwrap(),
        );
        request
    };
    assert_eq!(
        keyed
            .delete_voice(with_key(wire::DeleteVoiceRequest::default()))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::InvalidArgument
    );
    let deleted = keyed
        .delete_voice(with_key(request.clone()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(deleted.id, id);
    assert!(deleted.deleted);
    assert_eq!(
        keyed
            .delete_voice(with_key(request))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::NotFound
    );
}

struct ServerInstance {
    vox: Arc<Vox>,
    http: String,
    grpc: String,
    listeners: [JoinHandle<()>; 2],
}

impl ServerInstance {
    async fn start(assets: &Path, storage: &Path, configured: &Path) -> Self {
        let binaries = PathBuf::from(required_env("VOX_CUDA_TEST_BIN_DIR"));
        let parakeet = assets.join("parakeet");
        let vox = Arc::new(
            Vox::start_with_voice_storage(
                vox_stt::Config {
                    cuda_worker: binaries.join("vox-stt-cuda-worker"),
                    cuda_device: 0,
                    cuda_warmup_wav: parakeet.join("source.wav"),
                    parakeet_directory: parakeet,
                    silero_model: PathBuf::from(required_env("VOX_HTTP_TEST_SILERO")),
                    limits: Default::default(),
                },
                vox_tts::KokoroConfig {
                    cuda_worker: binaries.join("vox-kokoro-cuda-worker"),
                    cuda_device: 0,
                    model_directory: assets.join("kokoro"),
                },
                Some(ChatterboxVoice {
                    config: vox_tts::ChatterboxConfig::new(
                        binaries.join("vox-chatterbox-cuda-worker"),
                        assets.join("chatterbox"),
                        0,
                    ),
                    reference: Some(read_reference_wav(configured).unwrap()),
                }),
                Some(storage),
            )
            .unwrap(),
        );
        let turn = vox_stt::SmartTurn::load(&assets.join("smart-turn.onnx")).unwrap();
        let http = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let grpc = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http_address = format!("http://{}/v1", http.local_addr().unwrap());
        let grpc_address = format!("http://{}", grpc.local_addr().unwrap());
        let key = Some(KEY.split_whitespace().last().unwrap().to_owned());
        let app = vox::http::router(vox.clone(), key.clone(), 4 * 1024 * 1024).unwrap();
        let grpc_vox = vox.clone();
        let listeners = [
            tokio::spawn(async move { axum::serve(http, app).await.unwrap() }),
            tokio::spawn(async move {
                vox::grpc::serve_listener(grpc_vox, turn, grpc, key)
                    .await
                    .unwrap()
            }),
        ];
        Self {
            vox,
            http: http_address,
            grpc: grpc_address,
            listeners,
        }
    }

    async fn stop(self) {
        for handle in self.listeners {
            handle.abort();
            let _ = handle.await;
        }
        self.vox.shutdown().await;
    }
}

struct LiveCall {
    commands: mpsc::Sender<wire::ConverseClientMessage>,
    replies: tonic::Streaming<wire::ConverseServerMessage>,
}

impl LiveCall {
    async fn open(address: String, voice: &str) -> Self {
        let mut client = ConversationServiceClient::connect(address).await.unwrap();
        let (commands, rx) = mpsc::channel(4);
        commands
            .send(wire::ConverseClientMessage {
                msg: Some(Client::SessionUpdate(wire::ConversationSessionUpdate {
                    tts_model: CHATTERBOX_MODEL.into(),
                    voice: voice.into(),
                    sample_rate: 24_000,
                    ..Default::default()
                })),
            })
            .await
            .unwrap();
        let mut request = tonic::Request::new(ReceiverStream::new(rx));
        request.metadata_mut().insert(
            "x-api-key",
            KEY.split_whitespace().last().unwrap().parse().unwrap(),
        );
        let replies = client.converse(request).await.unwrap().into_inner();
        let mut call = Self { commands, replies };
        assert!(matches!(call.next().await, Server::SessionCreated(_)));
        call
    }

    async fn render(&mut self, generation: &str, voice: Option<String>) -> Result<Vec<u8>, String> {
        self.send(Client::ResponseStart(wire::ConversationResponseStart {
            generation_id: generation.into(),
            output: voice.map(|voice| wire::ConversationResponseOutput {
                voice: Some(voice),
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await;
        let expected = generation.to_owned();
        let created = loop {
            match self.next().await {
                Server::ResponseCreated(event) if event.generation_id == expected => {
                    break event.response_id
                }
                Server::Error(event) => return Err(event.code),
                _ => (),
            }
        };
        self.send(Client::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation.into(),
            delta: WAV_TEXT.into(),
            ..Default::default()
        }))
        .await;
        self.send(Client::ResponseCommit(wire::ConversationResponseCommit {
            generation_id: generation.into(),
        }))
        .await;
        let mut audio = Vec::new();
        loop {
            match self.next().await {
                Server::AudioDelta(event) if event.response_id == created => {
                    audio.extend(event.audio)
                }
                Server::ResponseDone(event) if event.response_id == created => return Ok(audio),
                Server::Error(event) => return Err(event.code),
                _ => (),
            }
        }
    }

    async fn next(&mut self) -> Server {
        timeout(Duration::from_secs(60), self.replies.message())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .msg
            .unwrap()
    }

    async fn send(&self, msg: Client) {
        self.commands
            .send(wire::ConverseClientMessage { msg: Some(msg) })
            .await
            .unwrap();
    }
}

async fn create(base: &str, sample: &Path, name: &str) -> String {
    let response = register(base, sample, name, true, true).await;
    assert_eq!(response.code, 200);
    serde_json::from_slice::<Value>(&response.body).unwrap()["id"]
        .as_str()
        .unwrap()
        .into()
}

async fn register(base: &str, sample: &Path, name: &str, authorized: bool, consent: bool) -> Reply {
    let name = format!("name={name}");
    let audio = format!("audio_sample=@{}", sample.display());
    let consent = format!("consent_attested={consent}");
    curl(
        &format!("{base}/audio/voices"),
        authorized,
        &["-F", &name, "-F", &audio, "-F", &consent],
    )
    .await
}

async fn speech(base: &str, model: &str, voice: Value) -> Reply {
    speech_at_speed(base, model, voice, 1.0).await
}

async fn speech_at_speed(base: &str, model: &str, voice: Value, speed: f32) -> Reply {
    let body = serde_json::json!({"input": WAV_TEXT, "model": model, "voice": voice, "speed": speed, "response_format": "wav"});
    curl(
        &format!("{base}/audio/speech"),
        true,
        &[
            "-H",
            "Content-Type: application/json",
            "-d",
            &body.to_string(),
        ],
    )
    .await
}

struct Reply {
    code: u16,
    body: Vec<u8>,
}

async fn curl(url: &str, with_key: bool, args: &[&str]) -> Reply {
    let mut curl = Command::new("curl");
    if with_key {
        curl.args(["-H", KEY]);
    }
    let Output {
        status,
        mut stdout,
        stderr,
    } = curl
        .args(["-sS", "--max-time", "180", "-w", "%{http_code}"])
        .args(args)
        .arg(url)
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(
        status.success(),
        "curl failed: {}",
        String::from_utf8_lossy(&stderr)
    );
    let marker = stdout.split_off(stdout.len() - 3);
    Reply {
        code: std::str::from_utf8(&marker).unwrap().parse().unwrap(),
        body: stdout,
    }
}

fn assert_wav(reply: &Reply) {
    assert_eq!(reply.code, 200);
    assert!(reply.body.starts_with(b"RIFF") && reply.body.len() > 44);
    assert!(reply.body[44..].iter().any(|byte| *byte != 0));
}

fn required_env(key: &str) -> String {
    std::env::var(key)
        .unwrap_or_else(|_| panic!("Set {key} for isolated Chatterbox voice acceptance"))
}
