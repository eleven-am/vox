//! Tests of the Python voice import.

use std::{fs, io, io::Cursor, path::Path};

use hound::{SampleFormat, WavSpec, WavWriter};

use super::import_python_voices;
use crate::voices::{Error, Store};

fn snapshot_voice(source: &Path, id: &str, name: &str, sample: f32) -> Vec<u8> {
    let directory = source.join(id);
    fs::create_dir_all(&directory).unwrap();
    let metadata = serde_json::json!({
        "id": id, "name": name, "language": "en-gb", "gender": "female",
        "description": "Custom cloned voice", "reference_text": "A private fixture.",
        "created_at": 1760000000
    });
    fs::write(
        directory.join("metadata.json"),
        serde_json::to_vec(&metadata).unwrap(),
    )
    .unwrap();
    let mut wav = Cursor::new(Vec::new());
    let mut writer = WavWriter::new(
        &mut wav,
        WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        },
    )
    .unwrap();
    for value in (0..15 * 16_000).map(|index| {
        if (3 * 16_000..13 * 16_000).contains(&index) {
            sample
        } else {
            0.0
        }
    }) {
        writer.write_sample(value).unwrap();
        writer.write_sample(value).unwrap();
    }
    writer.finalize().unwrap();
    let wav = wav.into_inner();
    fs::write(directory.join("reference.wav"), &wav).unwrap();
    wav
}

#[tokio::test]
async fn python_import_preserves_ids_metadata_and_original_reference_and_prepares_an_excerpt() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("python-voices");
    let target = root.path().join("rust-voices");
    let wav = snapshot_voice(&source, "a123b456", "Imported voice", 0.25);
    assert!(import_python_voices(&source, &target, false).await.is_err());
    assert!(!target.exists());
    assert_eq!(
        import_python_voices(&source, &target, true).await.unwrap(),
        1
    );
    assert_eq!(
        import_python_voices(&source, &target, true).await.unwrap(),
        0
    );
    let store = Store::open(&target).unwrap();
    let listed = store.list().await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, "a123b456");
    assert_eq!(listed[0].name, "Imported voice");
    assert_eq!(listed[0].language.as_deref(), Some("en-gb"));
    assert_eq!(listed[0].gender.as_deref(), Some("female"));
    assert_eq!(
        listed[0].description.as_deref(),
        Some("Custom cloned voice")
    );
    assert_eq!(store.reference_wav("a123b456").await.unwrap(), wav);
    let reference = store.reference("a123b456").await.unwrap();
    assert_eq!(reference.samples.len(), 10 * 16_000);
    assert!(reference.samples.iter().all(|sample| *sample == 0.25));
    store.delete("a123b456").await.unwrap();
    assert!(matches!(
        store.reference("a123b456").await,
        Err(Error::Missing)
    ));
    assert_eq!(
        fs::read(source.join("a123b456/reference.wav")).unwrap(),
        wav
    );
}

#[tokio::test]
async fn a_bad_or_conflicting_voice_rolls_back_every_new_row() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("python-voices");
    let target = root.path().join("rust-voices");
    snapshot_voice(&source, "b123b456", "Original", 0.25);
    import_python_voices(&source, &target, true).await.unwrap();
    snapshot_voice(&source, "a123b456", "Would be inserted", 0.25);
    snapshot_voice(&source, "b123b456", "Conflict", 0.4);
    let conflict = import_python_voices(&source, &target, true)
        .await
        .unwrap_err();
    assert_eq!(conflict.kind(), io::ErrorKind::AlreadyExists);
    let store = Store::open(&target).unwrap();
    let listed = store.list().await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].name, "Original");
    snapshot_voice(&source, "b123b456", "Original", 0.25);
    snapshot_voice(&source, "c123b456", "Silent", 0.0);
    let invalid = import_python_voices(&source, &target, true)
        .await
        .unwrap_err();
    assert_eq!(invalid.kind(), io::ErrorKind::InvalidData);
    assert_eq!(store.list().await.unwrap().len(), 1);
}

#[tokio::test]
async fn import_refuses_overlapping_stores_and_symbolic_reference_files() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("python-voices");
    snapshot_voice(&source, "a123b456", "Source", 0.25);
    assert!(import_python_voices(&source, &source.join("child"), true)
        .await
        .is_err());
    let voice = source.join("a123b456");
    fs::rename(voice.join("reference.wav"), voice.join("sample.wav")).unwrap();
    std::os::unix::fs::symlink(voice.join("sample.wav"), voice.join("reference.wav")).unwrap();
    let target = root.path().join("rust-voices");
    assert!(import_python_voices(&source, &target, true).await.is_err());
    assert!(Store::open(&target)
        .unwrap()
        .list()
        .await
        .unwrap()
        .is_empty());
}
