fn main() -> std::process::ExitCode {
    match vox_tts::run_pocket_worker() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(_) => std::process::ExitCode::FAILURE,
    }
}
