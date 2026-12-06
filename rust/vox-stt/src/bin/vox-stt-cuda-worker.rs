fn main() -> std::process::ExitCode {
    match vox_stt::run_cuda_worker() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(_) => std::process::ExitCode::FAILURE,
    }
}
