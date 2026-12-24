//! The saved-voice store: a private SQLite database of reference recordings,
//! with a bounded number of concurrent operations run off the async runtime.

mod database;
#[cfg(test)]
mod tests;

use std::{
    io,
    path::Path,
    sync::{Arc, Mutex, MutexGuard},
    time::{SystemTime, UNIX_EPOCH},
};

use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use tokio::sync::Semaphore;
use uuid::Uuid;
use vox_tts::{decode_reference_wav, ReferenceVoice};

use super::{
    ids::voice_id, reference::VoiceReference, Error, Metadata, NewVoice, Registration,
    MAX_METADATA_BYTES,
};

/// Most voices one store holds.
pub(super) const MAX_VOICES: i64 = 128;
const MAX_NAME_CHARS: usize = 100;
const MAX_STORE_OPERATIONS: usize = 4;
const MAX_STORED_REFERENCE_BYTES: u64 = 512 * 1024 * 1024;

/// A handle to one voice store; clones share the database.
#[derive(Clone)]
pub(crate) struct Store(Arc<Database>);

struct Database {
    connection: Mutex<Connection>,
    operations: Arc<Semaphore>,
    decoders: Arc<Semaphore>,
}

impl Store {
    /// Opens the store in `directory`, creating it private (mode 0700) with
    /// an empty database when missing. Fails when the directory or database
    /// is shared, linked or of an unknown schema.
    pub(crate) fn open(directory: &Path) -> io::Result<Self> {
        Ok(Self(Arc::new(Database {
            connection: Mutex::new(database::open(directory)?),
            operations: Arc::new(Semaphore::new(MAX_STORE_OPERATIONS)),
            decoders: Arc::new(Semaphore::new(1)),
        })))
    }

    /// Saves a new voice after checking its name and details and preparing
    /// its reference recording. Fails with [`Error::Full`] at capacity.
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

    /// Every saved voice, oldest first.
    pub(crate) async fn list(&self) -> Result<Vec<Metadata>, Error> {
        self.run(|connection| {
            let mut query = connection.prepare("SELECT id, name, language, gender, description FROM voices ORDER BY created_at, id")?;
            let rows = query.query_map([], |row| Ok(Metadata::stored(row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)))?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        })
        .await
    }

    /// The reference Chatterbox clones voice `id` from: its prepared excerpt,
    /// or the original recording when that needed no preparation.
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

    /// The original recording of voice `id` as a WAV file.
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

    /// Deletes voice `id`. Fails with [`Error::Missing`] when it is not saved.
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

    /// The database connection, for an import holding it for one transaction.
    pub(super) fn lock(&self) -> Result<MutexGuard<'_, Connection>, Error> {
        self.0.connection.lock().map_err(|_| Error::Unavailable)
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

/// Fails with [`Error::Full`] when `additional_bytes` more of references
/// would exceed the store's voice count or size limit.
pub(super) fn require_capacity(
    connection: &Connection,
    additional_bytes: u64,
) -> Result<(), Error> {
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

fn decode(wav: &[u8]) -> Result<ReferenceVoice, Error> {
    decode_reference_wav(wav).map_err(|error| match error {
        vox_tts::Error::Invalid(reason) => Error::Invalid(reason),
        _ => Error::Unavailable,
    })
}
