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

#[test]
fn workers_must_be_executable_regular_files() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let worker = dir.path().join("vox-chatterbox-cuda-worker");
    fs::write(&worker, b"#!/bin/sh\n").unwrap();
    for mode in [0o644, 0o664] {
        fs::set_permissions(&worker, fs::Permissions::from_mode(mode)).unwrap();
        let got = check_worker(&worker);
        assert!(
            matches!(&got, Err(message) if message.contains(&worker.display().to_string()) && message.contains("not executable")),
            "worker mode {mode:o}, got {got:?}, want a named executable error"
        );
    }
    fs::set_permissions(&worker, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(check_worker(&worker), Ok(()), "worker mode 755");
    assert!(
        check_worker(dir.path()).is_err(),
        "directory accepted as worker"
    );
}
