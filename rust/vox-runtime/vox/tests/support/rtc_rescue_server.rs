//! An isolated Vox HTTP and PondSocket server using pinned CPU fixtures.

use axum::{
    body::{to_bytes, Body},
    http::Request,
    Router,
};
use futures_util::SinkExt;
use serde_json::{json, Value};
use std::{
    env, fs,
    net::{Ipv4Addr, SocketAddr},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::{
    net::{TcpListener, TcpStream},
    time::timeout,
};
use tokio_stream::StreamExt;
use tokio_tungstenite::{
    connect_async,
    tungstenite::{client::IntoClientRequest, Message},
    MaybeTlsStream, WebSocketStream,
};
use tower::ServiceExt;
use vox::{
    rtc::{Ice, Rtc, Settings, SOCKET_PROTOCOL},
    Vox,
};

use super::{isis::Isis, rtc_rescue_wire::socket_frame};
use vox_runtime::cuda::model_assets::{manifest_assets, KOKORO_MANIFEST, PARAKEET_MANIFEST};

const RESCUE_JOIN_DEADLINE: Duration = Duration::from_secs(12);
const JOIN_RETRY_DELAY: Duration = Duration::from_millis(100);
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);
const SESSION_PATH: &str = "/v1/rtc/sessions";
const SOCKET_PATH: &str = "/v1/socket";
pub(super) type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

pub(super) struct Server {
    router: Router,
    address: SocketAddr,
    isis: Isis,
    task: tokio::task::JoinHandle<()>,
    _files: tempfile::TempDir,
}

impl Server {
    pub(super) async fn start() -> Self {
        let files = tempfile::tempdir().unwrap();
        let rtc = fixture_rtc(files.path());
        let isis = Isis::new().await;
        let router = rtc.router(isis.access()).await.unwrap();
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = router.clone();
        let task = tokio::spawn(async move { axum::serve(listener, server).await.unwrap() });
        Self {
            router,
            address,
            isis,
            task,
            _files: files,
        }
    }

    fn assertion(&self, method: &str, path: &str, subject: &str) -> String {
        self.isis
            .service_assertion(subject, "vox:converse", method, path)
    }

    pub(super) async fn create(&self, subject: &str) -> String {
        let assertion = self.assertion("POST", SESSION_PATH, subject);
        let response = self
            .router
            .clone()
            .oneshot(
                Request::post(SESSION_PATH)
                    .header("x-isis-assertion", assertion)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        body["session_id"].as_str().unwrap().to_owned()
    }

    pub(super) async fn join(&self, id: &str, subject: &str) -> Result<Socket, u64> {
        let mut request = format!("ws://{}{SOCKET_PATH}", self.address)
            .into_client_request()
            .unwrap();
        request.headers_mut().insert(
            "x-isis-assertion",
            self.assertion("GET", SOCKET_PATH, subject).parse().unwrap(),
        );
        request.headers_mut().insert(
            axum::http::header::SEC_WEBSOCKET_PROTOCOL,
            SOCKET_PROTOCOL.parse().unwrap(),
        );
        let (mut socket, response) = connect_async(request).await.unwrap();
        assert_eq!(
            response.headers()[axum::http::header::SEC_WEBSOCKET_PROTOCOL],
            SOCKET_PROTOCOL
        );
        socket
            .send(socket_frame(id, "JOIN_CHANNEL", "join", json!({})))
            .await
            .unwrap();
        while let Some(frame) = timeout(RESPONSE_TIMEOUT, socket.next()).await.unwrap() {
            if let Message::Text(json) = frame.unwrap() {
                let message: Value = serde_json::from_str(&json).unwrap();
                match message["event"].as_str() {
                    Some("ACKNOWLEDGE") => return Ok(socket),
                    Some("UNAUTHORIZED") => {
                        return Err(message["payload"]["code"].as_u64().unwrap())
                    }
                    _ => (),
                }
            }
        }
        panic!("control socket closed before joining")
    }

    pub(super) async fn rescue(&self, id: &str, subject: &str) -> Socket {
        self.rescue_within(id, subject, RESCUE_JOIN_DEADLINE).await
    }

    pub(super) async fn rescue_within(&self, id: &str, subject: &str, budget: Duration) -> Socket {
        timeout(budget, async {
            loop {
                match self.join(id, subject).await {
                    Ok(socket) => break socket,
                    Err(409) => tokio::time::sleep(JOIN_RETRY_DELAY).await,
                    Err(status) => panic!("the session creator was refused: {status}"),
                }
            }
        })
        .await
        .expect("Vox never opened the rescue window")
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn fixture_rtc(root: &Path) -> Arc<Rtc> {
    let parakeet = root.join("parakeet");
    let kokoro = root.join("kokoro");
    for (root, manifest) in [(&parakeet, PARAKEET_MANIFEST), (&kokoro, KOKORO_MANIFEST)] {
        for asset in manifest_assets(manifest) {
            let path = root.join(asset.filename());
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"transport fixture").unwrap();
        }
    }
    let worker = root.join("worker");
    fs::write(&worker, "#!/bin/sh\nprintf 'vox: cuda startup complete\\n' >&2\nprintf '{\"status\":\"ready\"}\\n'\nexec cat >/dev/null\n").unwrap();
    fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
    let vox = Vox::start(
        vox_stt::Config {
            cuda_worker: worker.clone(),
            cuda_device: 0,
            parakeet_directory: parakeet,
            silero_model: PathBuf::from(
                env::var_os("VOX_RTC_TEST_SILERO").expect("set the pinned Silero fixture path"),
            ),
            cuda_warmup_wav: PathBuf::new(),
            limits: Default::default(),
        },
        vox_tts::KokoroConfig {
            cuda_worker: worker,
            cuda_device: 0,
            model_directory: kokoro,
        },
        None,
    )
    .unwrap();
    let smart_turn = PathBuf::from(
        env::var_os("VOX_RTC_TEST_SMART_TURN").expect("set the pinned Smart Turn fixture path"),
    );
    Rtc::new(
        Arc::new(vox),
        vox_stt::SmartTurn::load(&smart_turn).unwrap(),
        Settings {
            udp: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            ice: Ice::default(),
            trace_negotiation: false,
        },
    )
    .unwrap()
}
