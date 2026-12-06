fn main() -> std::process::ExitCode {
    match vox_tts::run_kokoro_worker() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(_) => std::process::ExitCode::FAILURE,
    }
}
