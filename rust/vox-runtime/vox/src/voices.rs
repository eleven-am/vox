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
use vox_tts::{decode_reference_wav, ReferenceVoice, CHATTERBOX_MODEL};

const MAX_VOICES: i64 = 128;
const MAX_NAME_CHARS: usize = 100;
const MAX_STORE_OPERATIONS: usize = 4;

#[derive(Debug)]
pub(crate) enum Error {
    Invalid(&'static str),
    Missing,
    Full,
    Busy,
    Unavailable,
}

pub(crate) struct Metadata {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) model: &'static str,
    pub(crate) language: &'static str,
    pub(crate) is_cloned: bool,
}

pub(crate) struct Registration {
    pub(crate) voice: Metadata,
    pub(crate) created_at: i64,
}

impl Metadata {
    pub(crate) fn available(
        id: &str,
        name: &str,
        model: &'static str,
        language: &'static str,
        is_cloned: bool,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            model,
            language,
            is_cloned,
        }
    }

    fn stored(id: String, name: String) -> Self {
        Self {
            id,
            name,
            model: CHATTERBOX_MODEL,
            language: "en",
            is_cloned: true,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Store(Arc<Database>);

struct Database {
    connection: Mutex<Connection>,
    operations: Arc<Semaphore>,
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
        let connection = Connection::open_with_flags(
            database,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )
        .map_err(io::Error::other)?;
        connection
            .busy_timeout(Duration::from_millis(250))
            .map_err(io::Error::other)?;
        connection
            .execute_batch(
                "PRAGMA secure_delete = ON;
                 CREATE TABLE IF NOT EXISTS voices (
                     id TEXT PRIMARY KEY NOT NULL,
                     name TEXT NOT NULL,
                     created_at INTEGER NOT NULL,
                     wav BLOB NOT NULL
                 );",
            )
            .map_err(io::Error::other)?;
        Ok(Self(Arc::new(Database {
            connection: Mutex::new(connection),
            operations: Arc::new(Semaphore::new(MAX_STORE_OPERATIONS)),
        })))
    }

    pub(crate) async fn register(&self, name: String, wav: Vec<u8>) -> Result<Registration, Error> {
        if name.trim().is_empty()
            || name.chars().count() > MAX_NAME_CHARS
            || name.chars().any(char::is_control)
        {
            return Err(Error::Invalid(
                "Voice name must be 1–100 printable characters",
            ));
        }
        self.run(move |connection| {
            decode(&wav)?;
            let created_at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|_| Error::Unavailable)?
                .as_secs() as i64;
            let id = format!("voice_{}", Uuid::new_v4().simple());
            let transaction =
                connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let count = transaction.query_row("SELECT COUNT(*) FROM voices", [], |row| {
                row.get::<_, i64>(0)
            })?;
            if count >= MAX_VOICES {
                return Err(Error::Full);
            }
            transaction.execute(
                "INSERT INTO voices (id, name, created_at, wav) VALUES (?1, ?2, ?3, ?4)",
                params![id, name, created_at, wav],
            )?;
            transaction.commit()?;
            Ok(Registration {
                voice: Metadata::stored(id, name),
                created_at,
            })
        })
        .await
    }

    pub(crate) async fn list(&self) -> Result<Vec<Metadata>, Error> {
        self.run(|connection| {
            let mut query =
                connection.prepare("SELECT id, name FROM voices ORDER BY created_at, id")?;
            let rows = query.query_map([], |row| Ok(Metadata::stored(row.get(0)?, row.get(1)?)))?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        })
        .await
    }

    pub(crate) async fn reference(&self, id: &str) -> Result<ReferenceVoice, Error> {
        let wav = self.reference_wav(id).await?;
        decode(&wav).map_err(|_| Error::Unavailable)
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

fn voice_id(id: &str) -> Result<String, Error> {
    valid_id(id).then(|| id.to_owned()).ok_or(Error::Missing)
}

pub(crate) fn valid_id(id: &str) -> bool {
    id.strip_prefix("voice_").is_some_and(|suffix| {
        suffix.len() == 32
            && suffix
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    })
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
        let mut bytes = Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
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

    #[tokio::test]
    async fn references_persist_independently_and_delete_revokes_future_lookups() {
        let directory = tempfile::tempdir().unwrap();
        let storage = directory.path().join("store");
        let store = Store::open(&storage).unwrap();
        let a = store
            .register("First".into(), wav(300, 16_000))
            .await
            .unwrap()
            .voice;
        let b = store
            .register("Second".into(), wav(600, 16_000))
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
            vec![0; vox_tts::MAX_REFERENCE_BYTES + 1],
            wav(0, 16_000),
            wav(300, 8_000),
            wav(300, 48_001),
            b"bad wav".to_vec(),
        ] {
            assert!(matches!(
                store.register("Rejected".into(), sample).await,
                Err(Error::Invalid(_))
            ));
        }
        assert!(store.list().await.unwrap().is_empty());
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
