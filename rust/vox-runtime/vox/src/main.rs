use std::{
    env,
    error::Error,
    ffi::OsStr,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
};

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [operation, parakeet, warmup, silero, kokoro] if operation == "check-models" => {
            let vox = start_models(parakeet, warmup, silero, kokoro)?;
            println!("Parakeet and {} ready", vox.tts.capabilities().model);
            vox.shutdown();
            Ok(())
        }
        [operation, parakeet, warmup, silero, kokoro, smart_turn, listen] if operation == "serve" => {
            let listen: SocketAddr = listen.to_str().ok_or("invalid listen address")?.parse()?;
            let key = env::var("VOX_API_KEY").unwrap_or_default();
            let key = (!key.trim().is_empty()).then(|| key.trim().to_owned());
            if !listen.ip().is_loopback() && key.is_none() {
                return Err("VOX_API_KEY is required for a non-loopback listen address".into());
            }
            let smart_turn = vox_stt::SmartTurn::load(Path::new(smart_turn))?;
            smart_turn.warm().await?;
            let vox = Arc::new(start_models(parakeet, warmup, silero, kokoro)?);
            vox::grpc::serve(vox, vox_stt::EndpointModels::Acoustic(smart_turn), listen, key)
                .await?;
            Ok(())
        }
        _ => Err("Usage: vox check-models <parakeet-dir> <warmup-wav> <silero-onnx> <kokoro-dir>\n       vox serve <parakeet-dir> <warmup-wav> <silero-onnx> <kokoro-dir> <smart-turn-onnx> <listen-address>".into()),
    }
}

fn start_models(
    parakeet: &OsStr,
    warmup: &OsStr,
    silero: &OsStr,
    kokoro: &OsStr,
) -> Result<vox::Vox, Box<dyn Error>> {
    let stt = vox_stt::Config {
        cuda_worker: PathBuf::from("/usr/local/bin/vox-stt-cuda-worker"),
        cuda_device: 0,
        parakeet_directory: PathBuf::from(parakeet),
        silero_model: PathBuf::from(silero),
        cuda_warmup_wav: PathBuf::from(warmup),
        limits: vox_stt::Limits::default(),
    };
    let tts = vox_tts::KokoroConfig {
        cuda_worker: PathBuf::from("/usr/local/bin/vox-kokoro-cuda-worker"),
        cuda_device: 0,
        model_directory: PathBuf::from(kokoro),
    };
    Ok(vox::Vox::start(stt, tts)?)
}
