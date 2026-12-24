//! Behaviour of the SenseVoice recognizer through its public API.

use std::{
    ffi::OsStr,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
};

use vox_sensevoice::{Error, Recognizer};

fn models_dir() -> PathBuf {
    std::env::var_os("VOX_CONTEXT_MODELS")
        .map(PathBuf::from)
        .expect("VOX_CONTEXT_MODELS must name the speech-context models directory")
}

fn read_clip(models: &Path, name: &str) -> Vec<f32> {
    let mut reader =
        hound::WavReader::open(models.join("fixtures").join(name)).expect("fixture clip opens");
    let spec = reader.spec();
    assert_eq!(
        (spec.channels, spec.sample_rate, spec.bits_per_sample),
        (1, vox_sensevoice::SAMPLE_RATE as u32, 16)
    );
    reader
        .samples::<i16>()
        .map(|sample| f32::from(sample.expect("fixture sample decodes")) / 32768.0)
        .collect()
}

fn load(models: &Path, threads: usize) -> Recognizer {
    let directory = models.join("speech-context").join("sense-voice");
    Recognizer::create(
        &directory.join("model.int8.onnx"),
        &directory.join("tokens.txt"),
        threads,
    )
    .expect("the SenseVoice model loads")
}

#[test]
fn a_path_with_a_nul_byte_is_invalid_input() {
    let path = Path::new(OsStr::from_bytes(b"model\0.onnx"));
    assert!(matches!(
        Recognizer::create(path, Path::new("tokens.txt"), 1),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn a_thread_count_beyond_the_engine_range_is_invalid_input() {
    assert!(matches!(
        Recognizer::create(Path::new("model.onnx"), Path::new("tokens.txt"), usize::MAX),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn a_speech_clip_decodes_to_json_with_emotion_and_event_tags() {
    let models = models_dir();
    let recognizer = load(&models, 3);
    let clip = read_clip(&models, "sense/en.wav");

    let json = recognizer.decode_json(&clip[..40_000]).unwrap();

    assert!(json.contains("\"emotion\""), "{json}");
    assert!(json.contains("\"event\""), "{json}");
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn one_recognizer_decodes_from_several_threads() {
    let models = models_dir();
    let recognizer = load(&models, 1);
    let clip = read_clip(&models, "sense/en.wav");

    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| recognizer.decode_json(&clip[..40_000]).unwrap()))
            .collect();
        let results: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
    });
}
