use std::{
    fs, io,
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use rusqlite::{params, Connection, OpenFlags, OptionalExtension, TransactionBehavior};
use tokio::sync::Semaphore;
use uuid::Uuid;
use vox_stt::SAMPLE_RATE;
use vox_tts::{decode_reference_wav, ReferenceVoice, CHATTERBOX_MODEL};

const MAX_VOICES: i64 = 128;
const MAX_NAME_CHARS: usize = 100;
const MAX_STORE_OPERATIONS: usize = 4;
const MAX_STORED_REFERENCE_BYTES: u64 = 512 * 1024 * 1024;
pub(crate) const MAX_SOURCE_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const MAX_METADATA_BYTES: usize = 1024;

mod legacy;

pub use legacy::import_python_voices;

#[derive(Debug)]
pub(crate) enum Error {
    Invalid(&'static str),
    ModelSelection(crate::models::SelectionError),
    Missing,
    Full,
    Busy,
    Unavailable,
}

pub(crate) struct Metadata {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) model: &'static str,
    pub(crate) language: Option<String>,
    pub(crate) gender: Option<String>,
    pub(crate) description: Option<String>,
    pub(crate) is_cloned: bool,
}

pub(crate) struct Registration {
    pub(crate) voice: Metadata,
    pub(crate) created_at: i64,
}

pub(crate) struct NewVoice {
    pub(crate) name: String,
    pub(crate) audio: Vec<u8>,
    pub(crate) language: Option<String>,
    pub(crate) gender: Option<String>,
    pub(crate) reference_text: Option<String>,
}

struct VoiceReference {
    source: Vec<u8>,
    prepared: Option<Vec<u8>>,
}

impl VoiceReference {
    async fn prepare(audio: Vec<u8>, decoders: &Arc<Semaphore>) -> Result<Self, Error> {
        if audio.is_empty() || audio.len() > MAX_SOURCE_BYTES {
            return Err(Error::Invalid(
                "Voice audio must be nonempty and at most 8 MiB",
            ));
        }
        let slot = Arc::new(
            decoders
                .clone()
                .try_acquire_owned()
                .map_err(|_| Error::Busy)?,
        );
        if audio.starts_with(b"RIFF") && audio.get(8..12) == Some(b"WAVE") {
            return tokio::task::spawn_blocking(move || {
                let _slot = slot;
                let prepared = legacy::prepare_reference(&audio).map_err(invalid_reference)?;
                let prepared = (prepared != audio).then_some(prepared);
                Ok(Self {
                    source: audio,
                    prepared,
                })
            })
            .await
            .map_err(|_| Error::Unavailable)?;
        }
        let samples = tokio::time::timeout(
            Duration::from_secs(15),
            vox_stt::decode_audio_chunk(
                &audio,
                slot.clone(),
                None,
                SAMPLE_RATE as usize * legacy::MAX_SOURCE_SECONDS as usize,
            ),
        )
        .await
        .map_err(|_| Error::Unavailable)?
        .map_err(|error| match error {
            vox_stt::Error::InvalidAudio(_) => {
                Error::Invalid("Expected a supported voice reference of 1–30 seconds")
            }
            vox_stt::Error::RecordingDecode(error)
                if error.kind() == io::ErrorKind::InvalidData =>
            {
                Error::Invalid("Expected a supported voice reference of 1–30 seconds")
            }
            _ => Error::Unavailable,
        })?;
        drop(audio);
        tokio::task::spawn_blocking(move || {
            let _slot = slot;
            let prepared =
                legacy::prepare_samples(&samples, SAMPLE_RATE).map_err(invalid_reference)?;
            let source = legacy::encode_wave(&samples, SAMPLE_RATE).map_err(invalid_reference)?;
            let prepared = (prepared != source).then_some(prepared);
            Ok(Self { source, prepared })
        })
        .await
        .map_err(|_| Error::Unavailable)?
    }

    fn len(&self) -> u64 {
        (self.source.len() + self.prepared.as_ref().map_or(0, Vec::len)) as u64
    }
}

fn invalid_reference(_: io::Error) -> Error {
    Error::Invalid("Expected 1–30 seconds of clear, audible reference audio without heavy clipping")
}

impl Metadata {
    pub(crate) fn available(
        id: &str,
        name: &str,
        model: &'static str,
        language: &'static str,
        gender: Option<&'static str>,
        is_cloned: bool,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            model,
            language: Some(language.into()),
            gender: gender.map(Into::into),
            description: None,
            is_cloned,
        }
    }

    fn stored(
        id: String,
        name: String,
        language: Option<String>,
        gender: Option<String>,
        description: Option<String>,
    ) -> Self {
        Self {
            id,
            name,
            model: CHATTERBOX_MODEL,
            language,
            gender,
            description,
            is_cloned: true,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Store(Arc<Database>);

struct Database {
    connection: Mutex<Connection>,
    operations: Arc<Semaphore>,
    decoders: Arc<Semaphore>,
}

impl Store {
    pub(crate) fn open(directory: &Path) -> io::Result<Self> {
        match fs::DirBuilder::new().mode(0o700).create(directory) {
            Ok(()) => (),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (),
            Err(error) => return Err(error),
        }
        let metadata = fs::symlink_metadata(directory)?;
        if !metadata.is_dir() || metadata.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "Voice storage directory must be private (mode 0700) and not a symlink",
            ));
        }
        let database = directory.join("voices.sqlite3");
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&database)
        {
            Ok(_) => (),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (),
            Err(error) => return Err(error),
        }
        let metadata = fs::symlink_metadata(&database)?;
        if !metadata.is_file()
            || metadata.nlink() != 1
            || metadata.permissions().mode() & 0o077 != 0
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "Voice database must be a private regular file",
            ));
        }
        let mut connection = Connection::open_with_flags(
            database,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )
        .map_err(io::Error::other)?;
        connection
            .busy_timeout(Duration::from_millis(250))
            .map_err(io::Error::other)?;
        connection
            .execute_batch("PRAGMA secure_delete = ON;")
            .map_err(io::Error::other)?;
        let schema = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(io::Error::other)?;
        let version: u32 = schema
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .map_err(io::Error::other)?;
        if version > 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Unknown voice store schema",
            ));
        }
        if version == 0 {
            schema
                .execute_batch(
                    "CREATE TABLE IF NOT EXISTS voices (
                     id TEXT PRIMARY KEY NOT NULL,
                     name TEXT NOT NULL,
                     created_at INTEGER NOT NULL,
                     wav BLOB NOT NULL
                 );
                 ALTER TABLE voices ADD COLUMN language TEXT DEFAULT 'en';
                 ALTER TABLE voices ADD COLUMN gender TEXT;
                 ALTER TABLE voices ADD COLUMN description TEXT;
                 ALTER TABLE voices ADD COLUMN reference_text TEXT;
                 ALTER TABLE voices ADD COLUMN prepared_wav BLOB;
                 PRAGMA user_version = 1;",
                )
                .map_err(io::Error::other)?;
        }
        schema.commit().map_err(io::Error::other)?;
        Ok(Self(Arc::new(Database {
            connection: Mutex::new(connection),
            operations: Arc::new(Semaphore::new(MAX_STORE_OPERATIONS)),
            decoders: Arc::new(Semaphore::new(1)),
        })))
    }

    pub(crate) async fn register(&self, request: NewVoice) -> Result<Registration, Error> {
        let NewVoice {
            name,
            audio,
            language,
            gender,
            reference_text,
        } = request;
        let name = name.trim().to_owned();
        if name.is_empty()
            || name.chars().count() > MAX_NAME_CHARS
            || name.chars().any(char::is_control)
        {
            return Err(Error::Invalid(
                "Voice name must be 1–100 printable characters",
            ));
        }
        let language = voice_metadata(language)?;
        let gender = voice_metadata(gender)?;
        let reference_text = voice_metadata(reference_text)?;
        let reference = VoiceReference::prepare(audio, &self.0.decoders).await?;
        let description = "Custom cloned voice";
        self.run(move |connection| {
            let created_at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|_| Error::Unavailable)?
                .as_secs() as i64;
            let id = format!("voice_{}", Uuid::new_v4().simple());
            let transaction =
                connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
            require_capacity(&transaction, reference.len())?;
            transaction.execute(
                "INSERT INTO voices (id, name, created_at, wav, language, gender, description, reference_text, prepared_wav) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![id, name, created_at, reference.source, language, gender, description, reference_text, reference.prepared],
            )?;
            transaction.commit()?;
            Ok(Registration {
                voice: Metadata::stored(id, name, language, gender, Some(description.into())),
                created_at,
            })
        })
        .await
    }

    pub(crate) async fn list(&self) -> Result<Vec<Metadata>, Error> {
        self.run(|connection| {
            let mut query = connection.prepare("SELECT id, name, language, gender, description FROM voices ORDER BY created_at, id")?;
            let rows = query.query_map([], |row| Ok(Metadata::stored(row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)))?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        })
        .await
    }

    pub(crate) async fn reference(&self, id: &str) -> Result<ReferenceVoice, Error> {
        let id = voice_id(id)?;
        self.run(move |connection| {
            let wav: Vec<u8> = connection
                .query_row(
                    "SELECT coalesce(prepared_wav, wav) FROM voices WHERE id = ?1",
                    [id],
                    |row| row.get(0),
                )
                .optional()?
                .ok_or(Error::Missing)?;
            decode(&wav).map_err(|_| Error::Unavailable)
        })
        .await
    }

    pub(crate) async fn reference_wav(&self, id: &str) -> Result<Vec<u8>, Error> {
        let id = voice_id(id)?;
        self.run(move |connection| {
            connection
                .query_row("SELECT wav FROM voices WHERE id = ?1", [id], |row| {
                    row.get(0)
                })
                .optional()?
                .ok_or(Error::Missing)
        })
        .await
    }

    pub(crate) async fn delete(&self, id: &str) -> Result<(), Error> {
        if id.is_empty() {
            return Err(Error::Invalid("Voice ID is required"));
        }
        let id = voice_id(id)?;
        self.run(move |connection| {
            match connection.execute("DELETE FROM voices WHERE id = ?1", [id])? {
                1 => Ok(()),
                _ => Err(Error::Missing),
            }
        })
        .await
    }

    async fn run<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut Connection) -> Result<T, Error> + Send + 'static,
    ) -> Result<T, Error> {
        let database = self.0.clone();
        let slot = database
            .operations
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Busy)?;
        tokio::task::spawn_blocking(move || {
            let _slot = slot;
            let mut connection = database.connection.lock().map_err(|_| Error::Unavailable)?;
            operation(&mut connection)
        })
        .await
        .map_err(|_| Error::Unavailable)?
    }
}

fn voice_metadata(value: Option<String>) -> Result<Option<String>, Error> {
    if value
        .as_ref()
        .is_some_and(|value| value.len() > MAX_METADATA_BYTES || value.contains('\0'))
    {
        return Err(Error::Invalid(
            "Voice metadata exceeds its limit or contains a NUL byte",
        ));
    }
    Ok(value.filter(|value| !value.is_empty()))
}

fn voice_id(id: &str) -> Result<String, Error> {
    valid_id(id).then(|| id.to_owned()).ok_or(Error::Missing)
}

pub(crate) fn valid_id(id: &str) -> bool {
    legacy_id(id)
        || id
            .strip_prefix("voice_")
            .is_some_and(|suffix| hex_id(suffix, 32))
}

fn legacy_id(id: &str) -> bool {
    hex_id(id, 8)
}

fn hex_id(id: &str, digits: usize) -> bool {
    id.len() == digits
        && id
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn require_capacity(connection: &Connection, additional_bytes: u64) -> Result<(), Error> {
    let (count, stored) = connection.query_row(
        "SELECT count(*), coalesce(sum(length(wav) + coalesce(length(prepared_wav), 0)), 0) FROM voices",
        [],
        |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)),
    )?;
    let stored = u64::try_from(stored).map_err(|_| Error::Unavailable)?;
    if count >= MAX_VOICES || stored.saturating_add(additional_bytes) > MAX_STORED_REFERENCE_BYTES {
        return Err(Error::Full);
    }
    Ok(())
}

fn decode(wav: &[u8]) -> Result<ReferenceVoice, Error> {
    decode_reference_wav(wav).map_err(|error| match error {
        vox_tts::Error::Invalid(reason) => Error::Invalid(reason),
        _ => Error::Unavailable,
    })
}

impl From<rusqlite::Error> for Error {
    fn from(_: rusqlite::Error) -> Self {
        Self::Unavailable
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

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
        std::os::unix::fs::symlink(target.path(), symlink_directory.join("voices.sqlite3"))
            .unwrap();
        fs::hard_link(target.path(), hardlink_directory.join("voices.sqlite3")).unwrap();
        assert!(Store::open(&symlink_directory).is_err());
        assert!(Store::open(&hardlink_directory).is_err());
    }
}
