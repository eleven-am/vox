use std::{env, path::PathBuf, process::ExitCode};

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [operation, parakeet, warmup, silero, kokoro] = args.as_slice() else {
        eprintln!("Usage: vox check-models <parakeet-dir> <warmup-wav> <silero-onnx> <kokoro-dir>");
        return ExitCode::FAILURE;
    };
    if operation != "check-models" {
        eprintln!("Unsupported Vox operation");
        return ExitCode::FAILURE;
    }
    let stt = vox_stt::Config {
        cuda_worker: PathBuf::from("/usr/local/bin/vox-stt-cuda-worker"),
        cuda_device: 0,
        parakeet_directory: PathBuf::from(parakeet.as_os_str()),
        silero_model: PathBuf::from(silero.as_os_str()),
        cuda_warmup_wav: PathBuf::from(warmup.as_os_str()),
        limits: vox_stt::Limits::default(),
    };
    let tts = vox_tts::KokoroConfig {
        cuda_worker: PathBuf::from("/usr/local/bin/vox-kokoro-cuda-worker"),
        cuda_device: 0,
        model_directory: PathBuf::from(kokoro.as_os_str()),
    };
    match vox::Vox::start(stt, tts) {
        Ok(vox) => {
            println!("Parakeet and {} ready", vox.tts.capabilities().model);
            vox.shutdown();
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
