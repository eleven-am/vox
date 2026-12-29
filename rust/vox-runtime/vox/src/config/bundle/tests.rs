use super::*;

fn models_directory_with(entries: &[&str]) -> tempfile::TempDir {
    let models = tempfile::tempdir().unwrap();
    for entry in entries {
        let path = models.path().join(entry);
        if entry.contains('.') {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"x").unwrap();
        } else {
            fs::create_dir_all(path).unwrap();
        }
    }
    models
}

const COMPLETE_MODELS: [&str; 7] = [
    "smart-turn.onnx",
    "parakeet/source.wav",
    "kokoro",
    "chatterbox/default-voice.wav",
    "speech-context",
    "chatterbox",
    "parakeet",
];

fn without(missing: &str) -> tempfile::TempDir {
    let entries: Vec<&str> = COMPLETE_MODELS
        .into_iter()
        .filter(|entry| *entry != missing)
        .collect();
    models_directory_with(&entries)
}

fn failure(models: &tempfile::TempDir) -> String {
    Bundle::in_directory(models.path())
        .check()
        .unwrap_err()
        .to_string()
}

#[test]
fn paths_derive_from_the_models_directory() {
    let bundle = Bundle::in_directory(Path::new("/models"));
    assert_eq!(bundle.smart_turn, Path::new("/models/smart-turn.onnx"));
    assert_eq!(bundle.parakeet, Path::new("/models/parakeet"));
    assert_eq!(
        bundle.parakeet_warmup_wav,
        Path::new("/models/parakeet/source.wav")
    );
    assert_eq!(
        bundle.silero,
        Path::new("/usr/local/share/vox-stt/silero_vad.onnx")
    );
    assert_eq!(bundle.kokoro, Path::new("/models/kokoro"));
    assert_eq!(bundle.chatterbox, Path::new("/models/chatterbox"));
    assert_eq!(
        bundle.chatterbox_default_voice,
        Path::new("/models/chatterbox/default-voice.wav")
    );
    assert_eq!(bundle.speech_context, Path::new("/models/speech-context"));
    assert_eq!(
        bundle.chatterbox_worker(),
        Path::new("/usr/local/bin/vox-chatterbox-cuda-worker")
    );
    assert_eq!(
        bundle.stt_config().cuda_worker,
        Path::new("/usr/local/bin/vox-stt-cuda-worker")
    );
    assert_eq!(
        bundle.kokoro_config().cuda_worker,
        Path::new("/usr/local/bin/vox-kokoro-cuda-worker")
    );
}

#[test]
fn a_missing_smart_turn_model_is_named() {
    let message = failure(&without("smart-turn.onnx"));
    assert!(message.contains("smart-turn.onnx"), "{message}");
}

#[test]
fn a_missing_speech_context_directory_is_named() {
    let message = failure(&without("speech-context"));
    assert!(message.contains("speech-context"), "{message}");
}

#[test]
fn a_missing_default_voice_is_named() {
    let message = failure(&without("chatterbox/default-voice.wav"));
    assert!(message.contains("default-voice.wav"), "{message}");
}

#[test]
fn a_file_where_a_directory_belongs_is_named() {
    let models = without("kokoro");
    fs::write(models.path().join("kokoro"), b"x").unwrap();
    let message = failure(&models);
    assert!(message.contains("kokoro is not a directory"), "{message}");
}

#[test]
fn serve_treats_the_speech_context_directory_and_default_voice_as_optional() {
    let models = models_directory_with(&[]);
    let bundle = Bundle::in_directory(models.path());
    assert!(bundle.speech_context_if_present().unwrap().is_none());
    assert!(bundle.default_voice_if_present().is_none());
}

fn worker_file(dir: &Path, mode: u32) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let path = dir.join("vox-chatterbox-cuda-worker");
    fs::write(&path, b"#!/bin/sh\n").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
    path
}

#[test]
fn non_executable_worker_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    for mode in [0o644, 0o664] {
        let path = worker_file(dir.path(), mode);
        let got = check_worker(&path);
        assert!(
            matches!(&got, Err(message) if message.contains(&path.display().to_string()) && message.contains("not executable")),
            "input worker mode {mode:o}, got {got:?}, want an error naming the non-executable worker"
        );
    }
}

#[test]
fn directory_is_rejected_as_a_worker() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let got = check_worker(path);
    let want = Err(format!("{} is not a file", path.display()));
    assert_eq!(
        got, want,
        "input directory {path:?}, got {got:?}, want {want:?}"
    );
}

#[test]
fn executable_worker_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let path = worker_file(dir.path(), 0o755);
    let got = check_worker(&path);
    assert_eq!(
        got,
        Ok(()),
        "input worker mode 755, got {got:?}, want Ok(())"
    );
}

#[test]
fn missing_worker_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("missing-worker");
    let got = check_worker(&path);
    assert!(
        matches!(&got, Err(message) if message.contains(&path.display().to_string())),
        "input missing worker {path:?}, got {got:?}, want an error naming the missing worker"
    );
}
