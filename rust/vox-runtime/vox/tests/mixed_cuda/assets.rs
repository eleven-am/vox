//! Engine configuration taken from the isolated CUDA test environment.

use std::env;
use std::path::PathBuf;

pub(crate) fn settings() -> (vox_stt::Config, vox_tts::KokoroConfig, PathBuf) {
    let path = |name| PathBuf::from(env::var_os(name).unwrap_or_else(|| panic!("missing {name}")));
    let assets = path("VOX_STT_CUDA_TEST_ASSETS");
    let warmup = assets.join("source.wav");
    let workers = path("VOX_CUDA_TEST_BIN_DIR");
    let silero = env::var_os("VOX_LIVE_GRPC_SILERO")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../src/vox/streaming/assets/silero_vad.onnx")
        });
    (
        vox_stt::Config {
            cuda_worker: workers.join("vox-stt-cuda-worker"),
            cuda_device: 0,
            parakeet_directory: assets,
            silero_model: silero,
            cuda_warmup_wav: warmup.clone(),
            limits: vox_stt::Limits::default(),
        },
        vox_tts::KokoroConfig {
            cuda_worker: workers.join("vox-kokoro-cuda-worker"),
            cuda_device: 0,
            model_directory: path("VOX_KOKORO_CUDA_TEST_ASSETS"),
        },
        warmup,
    )
}
