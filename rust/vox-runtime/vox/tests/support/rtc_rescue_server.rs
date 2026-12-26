//! An isolated Vox HTTP and PondSocket server using pinned CPU fixtures.

use axum::{
    body::{to_bytes, Body},
    http::Request,
    Router,
};
use futures_util::SinkExt;
use isis_sdk::{testing::FakeIssuer, Caller, Credential, IssuerOptions, SubjectKind};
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
    access::{Access, Admission},
    rtc::{Ice, Rtc, Settings},
    Vox,
};
use vox_runtime::cuda::model_assets::{manifest_assets, KOKORO_MANIFEST, PARAKEET_MANIFEST};

const AUDIENCE: &str = "https://vox.test";
pub(super) type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

pub(super) struct Server {
    router: Router,
    address: SocketAddr,
    issuer: FakeIssuer,
    task: tokio::task::JoinHandle<()>,
    _files: tempfile::TempDir,
}

impl Server {
    pub(super) async fn start() -> Self {
        let files = tempfile::tempdir().unwrap();
        let rtc = fixture_rtc(files.path());
        let issuer = FakeIssuer::new().unwrap();
        let access = Access::with_issuer(
            issuer.issuer(IssuerOptions::new()).await.unwrap(),
            &Admission {
                audience: AUDIENCE.into(),
                trusted_proxies: Vec::new(),
            },
        )
        .unwrap();
        let router = rtc.router(access).await.unwrap();
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = router.clone();
        let task = tokio::spawn(async move { axum::serve(listener, server).await.unwrap() });
        Self {
            router,
            address,
            issuer,
            task,
            _files: files,
        }
    }

    fn assertion(&self, method: &str, path: &str, subject: &str) -> String {
        let mut caller = Caller::new(subject, SubjectKind::Service, Credential::Oauth);
        caller.scopes.push("vox:converse".into());
        self.issuer
            .assertion_bound_to(AUDIENCE, &caller, method, &format!("{AUDIENCE}{path}"))
            .unwrap()
    }

    pub(super) async fn post(&self, path: &str, subject: &str) -> Value {
        let assertion = self.assertion("POST", path, subject);
        let response = self
            .router
            .clone()
            .oneshot(
                Request::post(path)
                    .header("x-isis-assertion", assertion)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap()
    }

    pub(super) async fn join(&self, id: &str, subject: &str) -> Result<Socket, u64> {
        let path = "/v1/socket";
        let mut request = format!("ws://{}{path}", self.address)
            .into_client_request()
            .unwrap();
        request.headers_mut().insert(
            "x-isis-assertion",
            self.assertion("GET", path, subject).parse().unwrap(),
        );
        request.headers_mut().insert(
            axum::http::header::SEC_WEBSOCKET_PROTOCOL,
            "vox.v1".parse().unwrap(),
        );
        let (mut socket, response) = connect_async(request).await.unwrap();
        assert_eq!(
            response.headers()[axum::http::header::SEC_WEBSOCKET_PROTOCOL],
            "vox.v1"
        );
        socket.send(Message::Text(json!({"action":"JOIN_CHANNEL", "event":"join", "payload":{}, "requestId":"join", "channelName":format!("/rtc/{id}")}).to_string().into())).await.unwrap();
        while let Some(frame) = timeout(Duration::from_secs(5), socket.next())
            .await
            .unwrap()
        {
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
