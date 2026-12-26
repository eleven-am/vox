//! Loopback RTC rescue with fixture workers and the pinned CPU Smart Turn model.

use std::{
    env, fs,
    net::{Ipv4Addr, SocketAddr},
    os::unix::fs::PermissionsExt,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::{to_bytes, Body},
    http::Request,
    Router,
};
use futures_util::SinkExt;
use isis_sdk::{testing::FakeIssuer, Caller, Credential, IssuerOptions, SubjectKind};
use opus::{Channels, Decoder};
use rtc::{
    media_stream::MediaStreamTrack,
    rtp_transceiver::rtp_sender::{
        RTCRtpCodec, RTCRtpCodecParameters, RTCRtpEncodingParameters, RtpCodecKind,
    },
};
use serde_json::{json, Value};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::mpsc,
    time::{sleep, timeout, Instant},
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
use webrtc::{
    data_channel::{DataChannel, DataChannelEvent},
    media_stream::{
        track_local::static_rtp::TrackLocalStaticRTP,
        track_remote::{TrackRemote, TrackRemoteEvent},
    },
    peer_connection::{
        MediaEngine, PeerConnection, PeerConnectionBuilder, PeerConnectionEventHandler,
        RTCIceCandidateInit, RTCPeerConnectionIceEvent, RTCSessionDescription,
    },
};

const AUDIENCE: &str = "https://vox.test";
type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct Server {
    router: Router,
    address: SocketAddr,
    issuer: FakeIssuer,
    task: tokio::task::JoinHandle<()>,
    _files: tempfile::TempDir,
}

impl Server {
    async fn start() -> Self {
        let files = tempfile::tempdir().unwrap();
        let parakeet = files.path().join("parakeet");
        let kokoro = files.path().join("kokoro");
        for (root, manifest) in [(&parakeet, PARAKEET_MANIFEST), (&kokoro, KOKORO_MANIFEST)] {
            for asset in manifest_assets(manifest) {
                let path = root.join(asset.filename());
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, b"transport fixture").unwrap();
            }
        }
        let worker = files.path().join("worker");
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
        let rtc = Rtc::new(
            Arc::new(vox),
            vox_stt::SmartTurn::load(&smart_turn).unwrap(),
            Settings {
                udp: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
                ice: Ice::default(),
                trace_negotiation: false,
            },
        )
        .unwrap();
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

    async fn post(&self, path: &str, subject: &str) -> Value {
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

    async fn join(&self, id: &str, subject: &str) -> Result<Socket, u64> {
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

struct Receiver {
    candidates: mpsc::Sender<RTCIceCandidateInit>,
    frames: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl PeerConnectionEventHandler for Receiver {
    async fn on_ice_candidate(&self, event: RTCPeerConnectionIceEvent) {
        let mut candidate = event.candidate.to_json().unwrap();
        candidate.sdp_mid = None;
        candidate.sdp_mline_index = Some(0);
        let _ = self.candidates.send(candidate).await;
    }

    async fn on_track(&self, track: Arc<dyn TrackRemote>) {
        let frames = self.frames.clone();
        tokio::spawn(async move {
            let mut decoder = Decoder::new(48_000, Channels::Mono).unwrap();
            let mut samples = [0; 5760];
            while let Some(event) = track.poll().await {
                if let TrackRemoteEvent::OnRtpPacket(packet) = event {
                    if decoder
                        .decode(&packet.payload, &mut samples, false)
                        .unwrap()
                        > 0
                    {
                        frames.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        });
    }
}

struct Browser {
    peer: Box<dyn PeerConnection>,
    data: Arc<dyn DataChannel>,
    frames: Arc<AtomicUsize>,
    local_candidates: mpsc::Receiver<RTCIceCandidateInit>,
}

impl Browser {
    async fn new() -> Self {
        let frames = Arc::new(AtomicUsize::new(0));
        let (candidates, local) = mpsc::channel(64);
        let handler = Receiver {
            candidates,
            frames: frames.clone(),
        };
        let mut media = MediaEngine::default();
        let codec = RTCRtpCodec {
            mime_type: "audio/opus".into(),
            clock_rate: 48_000,
            channels: 2,
            sdp_fmtp_line: "minptime=10;useinbandfec=1".into(),
            ..Default::default()
        };
        media
            .register_codec(
                RTCRtpCodecParameters {
                    rtp_codec: codec.clone(),
                    payload_type: 109,
                },
                RtpCodecKind::Audio,
            )
            .unwrap();
        let peer = PeerConnectionBuilder::new()
            .with_udp_addrs(vec![SocketAddr::from((Ipv4Addr::LOCALHOST, 0))])
            .with_media_engine(media)
            .with_handler(Arc::new(handler))
            .build()
            .await
            .unwrap();
        let data = peer.create_data_channel("vox-control", None).await.unwrap();
        let track = Arc::new(TrackLocalStaticRTP::new(MediaStreamTrack::new(
            "browser".into(),
            "mic".into(),
            "mic".into(),
            RtpCodecKind::Audio,
            vec![RTCRtpEncodingParameters {
                codec,
                ..Default::default()
            }],
        )));
        peer.add_track(track).await.unwrap();
        Self {
            peer: Box::new(peer),
            data,
            frames,
            local_candidates: local,
        }
    }

    async fn connect(mut socket: Socket, id: &str, generation: u64) -> Self {
        timeout(Duration::from_secs(10), async {
            let mut browser = Self::new().await;
            let peer = &browser.peer;
            let offer = peer.create_offer(None).await.unwrap();
            peer.set_local_description(offer.clone()).await.unwrap();
            send(&mut socket, id, "rtc.offer", json!({"sdp": offer.sdp, "restart": generation > 1, "generation": generation})).await;
            loop {
                tokio::select! {
                    Some(candidate) = browser.local_candidates.recv() => send(&mut socket, id, "rtc.ice_candidate", json!({"candidate":candidate, "generation":generation})).await,
                    frame = socket.next() => match frame {
                        Some(Ok(Message::Close(_))) => break,
                        Some(Ok(Message::Text(json))) => {
                            let message: Value = serde_json::from_str(&json).unwrap();
                            let payload = &message["payload"];
                            match message["event"].as_str() {
                                Some("rtc.answer") => peer.set_remote_description(RTCSessionDescription::answer(payload["answer"]["sdp"].as_str().unwrap().into()).unwrap()).await.unwrap(),
                                Some("rtc.ice_candidate") if payload["candidate"].is_object() => {
                                    let candidate = serde_json::from_value(payload["candidate"].clone()).unwrap();
                                    peer.add_ice_candidate(candidate).await.unwrap();
                                }
                                Some("error" | "rtc.signaling_error" | "rtc.session.closed") => panic!("negotiation failed: {message}"),
                                _ => (),
                            }
                        }
                        None => panic!("setup socket ended without a close frame"),
                        _ => (),
                    }
                }
            }
            Self::wait_ready(browser.data.as_ref()).await;
            browser
        }).await.expect("RTC socket did not hand off to the data channel")
    }

    async fn wait_ready(data: &dyn DataChannel) {
        while let Some(event) = data.poll().await {
            if let DataChannelEvent::OnMessage(message) = event {
                let event: Value = serde_json::from_slice(&message.data).unwrap();
                if event["event"] == "rtc.control.ready" {
                    return;
                }
            }
        }
        panic!("the data channel closed before Vox handed off control");
    }

    async fn restart_in_band(&self, generation: u64) -> Self {
        let mut replacement = Self::new().await;
        let offer = replacement.peer.create_offer(None).await.unwrap();
        replacement
            .peer
            .set_local_description(offer.clone())
            .await
            .unwrap();
        let signalling = json!({
            "control": true, "event": "rtc.offer",
            "payload": {"sdp": offer.sdp, "restart": true, "generation": generation}
        });
        self.data.send_text(&signalling.to_string()).await.unwrap();
        timeout(Duration::from_secs(8), async {
            loop {
                tokio::select! {
                    Some(candidate) = replacement.local_candidates.recv() => {
                        let signalling = json!({
                            "control": true, "event": "rtc.ice_candidate",
                            "payload": {"candidate": candidate, "generation": generation}
                        });
                        self.data.send_text(&signalling.to_string()).await.unwrap();
                    }
                    Some(event) = self.data.poll() => {
                        if let DataChannelEvent::OnMessage(message) = event {
                            let message: Value = serde_json::from_slice(&message.data).unwrap();
                            let payload = &message["payload"];
                            match message["event"].as_str() {
                                Some("rtc.answer") if payload["generation"] == generation => {
                                    replacement.peer.set_remote_description(RTCSessionDescription::answer(
                                        payload["answer"]["sdp"].as_str().unwrap().into(),
                                    ).unwrap()).await.unwrap();
                                }
                                Some("rtc.ice_candidate") if payload["generation"] == generation && payload["candidate"].is_object() => {
                                    replacement.peer.add_ice_candidate(serde_json::from_value(payload["candidate"].clone()).unwrap()).await.unwrap();
                                }
                                Some("rtc.signaling_error") => panic!("in-band offer failed: {payload}"),
                                _ => (),
                            }
                        }
                    }
                    () = Self::wait_ready(replacement.data.as_ref()) => break,
                }
            }
        }).await.expect("the ICE restart and new channel must complete over the previous data channel");
        replacement
    }

    async fn verify_audio(&self) {
        let before = self.frames.load(Ordering::Relaxed);
        sleep(Duration::from_millis(650)).await;
        assert!(
            self.frames.load(Ordering::Relaxed) >= before + 10,
            "decoded audio did not continue after closing the setup socket"
        );
    }

    async fn verify_stopped(&self) {
        sleep(Duration::from_millis(500)).await;
        let after = self.frames.load(Ordering::Relaxed);
        sleep(Duration::from_millis(500)).await;
        assert_eq!(
            self.frames.load(Ordering::Relaxed),
            after,
            "media kept flowing"
        );
    }
}

async fn send(socket: &mut Socket, id: &str, event: &str, payload: Value) {
    socket.send(Message::Text(json!({"action":"BROADCAST", "event":event, "payload":payload, "requestId":event, "channelName":format!("/rtc/{id}")}).to_string().into())).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires localhost TCP/UDP, eSpeak NG and the pinned Silero and Smart Turn fixtures"]
async fn rtc_audio_survives_socket_closure_and_creator_rescue() {
    let server = Server::start().await;
    let created = server.post("/v1/rtc/sessions", "alice").await;
    let id = created["session_id"].as_str().unwrap();
    let first = Browser::connect(server.join(id, "alice").await.unwrap(), id, 1).await;
    first.verify_audio().await;
    let restarted = first.restart_in_band(2).await;
    let _ = first.peer.close().await;
    restarted.verify_audio().await;
    restarted.data.close().await.unwrap();
    let denied = server.join(id, "bob").await;
    assert!(matches!(denied, Err(404)));
    let rescue = timeout(Duration::from_secs(5), async {
        loop {
            match server.join(id, "alice").await {
                Ok(socket) => break socket,
                Err(409) => sleep(Duration::from_millis(100)).await,
                Err(status) => panic!("the creator was refused: {status}"),
            }
        }
    })
    .await
    .unwrap();
    let restored = Browser::connect(rescue, id, 3).await;
    restored.verify_audio().await;
    restored
        .data
        .send_text(r#"{"control":true,"event":"rtc.close","payload":{}}"#)
        .await
        .unwrap();
    restored.verify_stopped().await;
    let _ = restored.peer.close().await;
    let _ = restarted.peer.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires localhost TCP/UDP, eSpeak NG and the pinned Silero and Smart Turn fixtures"]
async fn rtc_audio_ends_when_the_rescue_window_expires() {
    let server = Server::start().await;
    let created = server.post("/v1/rtc/sessions", "alice").await;
    let id = created["session_id"].as_str().unwrap();
    let browser = Browser::connect(server.join(id, "alice").await.unwrap(), id, 1).await;
    browser.verify_audio().await;
    let lost = Instant::now();
    browser.data.close().await.unwrap();
    tokio::time::sleep_until(lost + Duration::from_secs(13)).await;
    browser.verify_audio().await;
    tokio::time::sleep_until(lost + Duration::from_secs(16)).await;
    browser.verify_stopped().await;
    assert!(matches!(server.join(id, "alice").await, Err(404)));
    let _ = browser.peer.close().await;
}
