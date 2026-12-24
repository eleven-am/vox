//! Tests of the voice store.

use std::{
    fs,
    io::Cursor,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    time::Duration,
};

use rusqlite::{params, Connection};
use vox_stt::SAMPLE_RATE;
use vox_tts::CHATTERBOX_MODEL;

use super::{Store, MAX_STORE_OPERATIONS};
use crate::voices::{Error, NewVoice, MAX_SOURCE_BYTES};

fn wav(sample: i16, frames: usize) -> Vec<u8> {
    wav_at(16_000, sample, frames)
}

fn wav_at(sample_rate: u32, sample: i16, frames: usize) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(&mut bytes, spec).unwrap();
    for _ in 0..frames {
        writer.write_sample(sample).unwrap();
    }
    writer.finalize().unwrap();
    bytes.into_inner()
}

fn new_voice(name: &str, audio: Vec<u8>) -> NewVoice {
    NewVoice {
        name: name.into(),
        audio,
        language: None,
        gender: None,
        reference_text: None,
    }
}

#[tokio::test]
async fn a_streaming_wav_reference_registers() {
    let directory = tempfile::tempdir().unwrap();
    let store = Store::open(&directory.path().join("store")).unwrap();
    let mut audio = wav(300, 16_000);
    audio[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    audio[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
    store.register(new_voice("Streamed", audio)).await.unwrap();
}

#[tokio::test]
async fn references_persist_independently_and_delete_revokes_future_lookups() {
    let directory = tempfile::tempdir().unwrap();
    let storage = directory.path().join("store");
    let store = Store::open(&storage).unwrap();
    let a = store
        .register(new_voice("First", wav(300, 16_000)))
        .await
        .unwrap()
        .voice;
    let b = store
        .register(new_voice("Second", wav(600, 16_000)))
        .await
        .unwrap()
        .voice;
    assert_ne!(a.id, b.id);
    drop(store);

    let store = Store::open(&storage).unwrap();
    assert_eq!(store.list().await.unwrap().len(), 2);
    let reference = store.reference(&a.id).await.unwrap();
    assert_eq!(reference.samples[0], 300.0 / 32768.0);
    assert_eq!(
        store.reference(&b.id).await.unwrap().samples[0],
        600.0 / 32768.0
    );
    store.delete(&a.id).await.unwrap();
    assert!(matches!(store.reference(&a.id).await, Err(Error::Missing)));
    assert!(matches!(store.delete(&a.id).await, Err(Error::Missing)));
    assert!(matches!(
        store.delete("").await,
        Err(Error::Invalid("Voice ID is required"))
    ));
    assert_eq!(store.list().await.unwrap()[0].id, b.id);
    assert_eq!(reference.samples[0], 300.0 / 32768.0);
}

#[tokio::test]
async fn references_from_the_pocket_schema_keep_their_ids_and_audio() {
    let directory = tempfile::tempdir().unwrap();
    let storage = directory.path().join("store");
    fs::DirBuilder::new().mode(0o700).create(&storage).unwrap();
    let database = storage.join("voices.sqlite3");
    let file = fs::OpenOptions::new()
        .mode(0o600)
        .write(true)
        .create_new(true)
        .open(&database)
        .unwrap();
    drop(file);
    let connection = Connection::open(&database).unwrap();
    connection.execute_batch("CREATE TABLE voices (id TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL, created_at INTEGER NOT NULL, wav BLOB NOT NULL)").unwrap();
    let id = "voice_a123a123a123a123a123a123a123a123";
    connection
        .execute(
            "INSERT INTO voices VALUES (?1, ?2, ?3, ?4)",
            params![id, "Saved", 100, wav(300, 16_000)],
        )
        .unwrap();
    drop(connection);
    let store = Store::open(&storage).unwrap();
    let listed = store.list().await.unwrap();
    assert_eq!(listed[0].id, id);
    assert_eq!(listed[0].model, CHATTERBOX_MODEL);
    let reference = store.reference(id).await.unwrap();
    assert_eq!(reference.samples.len(), 16_000);
    assert_eq!(reference.samples[0], 300.0 / 32768.0);
}

#[tokio::test]
async fn invalid_wavs_are_never_committed() {
    let directory = tempfile::tempdir().unwrap();
    let store = Store::open(&directory.path().join("store")).unwrap();
    for sample in [
        vec![0; MAX_SOURCE_BYTES + 1],
        wav(0, 16_000),
        wav(300, 8_000),
        wav(300, 30 * 16_000 + 1),
        b"RIFF\x00\x00\x00\x00WAVE".to_vec(),
    ] {
        assert!(matches!(
            store.register(new_voice("Rejected", sample)).await,
            Err(Error::Invalid(_))
        ));
    }
    assert!(store.list().await.unwrap().is_empty());
}

#[tokio::test]
async fn longer_voice_keeps_download_and_metadata_separate_from_synthesis_excerpt() {
    let directory = tempfile::tempdir().unwrap();
    let store = Store::open(&directory.path().join("store")).unwrap();
    let original = wav_at(48_000, 800, 30 * 48_000);
    assert!(original.len() > vox_tts::MAX_REFERENCE_BYTES);
    let registration = store
        .register(NewVoice {
            name: "  Named reference  ".into(),
            audio: original.clone(),
            language: Some("fr".into()),
            gender: Some("female".into()),
            reference_text: Some("Reference phrase.".into()),
        })
        .await
        .unwrap();
    let id = registration.voice.id;
    assert_eq!(registration.voice.name, "Named reference");
    assert_eq!(store.reference_wav(&id).await.unwrap(), original);
    let excerpt = store.reference(&id).await.unwrap();
    assert_eq!(excerpt.sample_rate, 48_000);
    assert_eq!(excerpt.samples.len(), 10 * 48_000);
    let listed = store.list().await.unwrap();
    assert_eq!(listed[0].language.as_deref(), Some("fr"));
    assert_eq!(listed[0].gender.as_deref(), Some("female"));
    assert_eq!(
        listed[0].description.as_deref(),
        Some("Custom cloned voice")
    );
    let stored: String = store
        .run(move |db| {
            Ok(db.query_row(
                "SELECT reference_text FROM voices WHERE id = ?1",
                [id],
                |row| row.get(0),
            )?)
        })
        .await
        .unwrap();
    assert_eq!(stored, "Reference phrase.");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn encoded_registration_stores_a_valid_wav_and_a_voice_excerpt() {
    let directory = tempfile::tempdir().unwrap();
    let store = Store::open(&directory.path().join("store")).unwrap();
    let input = directory.path().join("fixture.wav");
    fs::write(&input, wav(800, 4 * 16_000)).unwrap();
    let encoded = tokio::process::Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(input)
        .args(["-f", "flac", "pipe:1"])
        .output()
        .await
        .unwrap();
    assert!(encoded.status.success());
    let voice = store
        .register(new_voice("Encoded reference", encoded.stdout))
        .await
        .unwrap();
    let reference = store.reference_wav(&voice.voice.id).await.unwrap();
    let decoded = hound::WavReader::new(Cursor::new(reference)).unwrap();
    assert_eq!(decoded.spec().sample_rate, SAMPLE_RATE);
    assert_eq!(decoded.duration(), 4 * SAMPLE_RATE);
    assert_eq!(
        store
            .reference(&voice.voice.id)
            .await
            .unwrap()
            .samples
            .len(),
        4 * SAMPLE_RATE as usize
    );
}

#[tokio::test]
async fn cancelled_store_caller_does_not_release_active_database_capacity() {
    let directory = tempfile::tempdir().unwrap();
    let store = Store::open(&directory.path().join("store")).unwrap();
    let mut operations = Vec::new();
    for index in 0..MAX_STORE_OPERATIONS {
        let store = store.clone();
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let task = tokio::spawn(async move {
            store
                .run(move |_| {
                    let _ = entered.send(());
                    wait.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(())
                })
                .await
        });
        let first_started = if index == 0 {
            started.await.unwrap();
            None
        } else {
            Some(started)
        };
        operations.push((task, first_started, release));
    }
    let (caller, _, release) = operations.remove(0);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while store.0.operations.available_permits() != 0 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    caller.abort();
    assert!(caller.await.unwrap_err().is_cancelled());
    assert!(matches!(store.list().await, Err(Error::Busy)));
    release.send(()).unwrap();
    for (_, _, release) in &operations {
        release.send(()).unwrap();
    }
    for (task, started, _) in operations {
        started.unwrap().await.unwrap();
        task.await.unwrap().unwrap();
    }
    assert!(store.list().await.unwrap().is_empty());
}

#[test]
fn refuses_database_symlinks_and_hard_links() {
    let directory = tempfile::tempdir().unwrap();
    let target = tempfile::NamedTempFile::new().unwrap();
    let symlink_directory = directory.path().join("symlink");
    let hardlink_directory = directory.path().join("hardlink");
    for path in [&symlink_directory, &hardlink_directory] {
        fs::DirBuilder::new().mode(0o700).create(path).unwrap();
    }
    std::os::unix::fs::symlink(target.path(), symlink_directory.join("voices.sqlite3")).unwrap();
    fs::hard_link(target.path(), hardlink_directory.join("voices.sqlite3")).unwrap();
    assert!(Store::open(&symlink_directory).is_err());
    assert!(Store::open(&hardlink_directory).is_err());
}
