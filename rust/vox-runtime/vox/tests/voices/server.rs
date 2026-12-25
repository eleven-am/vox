//! A running Vox serving HTTP and gRPC on local listeners, with the acceptance environment.

use crate::isis;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use vox::{ChatterboxVoice, Vox};
use vox_tts::read_reference_wav;

pub(crate) struct ServerInstance {
    pub(crate) vox: Arc<Vox>,
    pub(crate) http: String,
    pub(crate) grpc: String,
    pub(crate) listeners: [JoinHandle<()>; 2],
}

impl ServerInstance {
    pub(crate) async fn start(assets: &Path, storage: &Path, configured: &Path) -> Self {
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
        isis::install().await;
        let access = isis::access();
        let app = vox::http::router(vox.clone(), access.clone(), 4 * 1024 * 1024).unwrap();
        let grpc_vox = vox.clone();
        let listeners = [
            tokio::spawn(async move {
                axum::serve(
                    http,
                    app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
                )
                .await
                .unwrap()
            }),
            tokio::spawn(async move {
                vox::grpc::serve_listener(grpc_vox, turn, grpc, access)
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

    pub(crate) async fn stop(self) {
        for handle in self.listeners {
            handle.abort();
            let _ = handle.await;
        }
        self.vox.shutdown().await;
    }
}

/// `message` as a gRPC request carrying a fresh acceptance assertion.
pub(crate) fn with_key<T>(message: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(message);
    request
        .metadata_mut()
        .insert("x-isis-assertion", isis::assertion().parse().unwrap());
    request
}

pub(crate) fn required_env(key: &str) -> String {
    std::env::var(key)
        .unwrap_or_else(|_| panic!("Set {key} for isolated Chatterbox voice acceptance"))
}
