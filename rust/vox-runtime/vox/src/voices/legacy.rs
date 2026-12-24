//! Import of a Python Vox voices directory into a voice store, keeping each
//! voice's ID, details and original recording.

#[cfg(test)]
mod tests;

use std::{
    fs::{self, File, Metadata},
    io::{self, Read},
    os::unix::fs::MetadataExt,
    path::Path,
};

use rustix::fs::{open, openat, Mode, OFlags};
use serde::Deserialize;

use super::{
    ids::legacy_id,
    preparation::{invalid, prepare_reference},
    store::{require_capacity, MAX_VOICES},
    Error, Store,
};

const MAX_METADATA: u64 = 16 * 1024;
const MAX_WAV: u64 = 48 * 1024 * 1024;

#[derive(Deserialize)]
struct LegacyMetadata {
    id: String,
    name: String,
    language: Option<String>,
    gender: Option<String>,
    description: Option<String>,
    reference_text: Option<String>,
    #[serde(default)]
    created_at: i64,
}

/// Imports every voice of the Python Vox voices directory `source` into the
/// store at `destination`, returning how many were new.
///
/// Requires `consent_attested`. The import is one transaction: a voice that
/// is invalid or conflicts with a stored one of the same ID imports nothing.
/// Voices already stored unchanged are skipped. Fails when the directories
/// overlap or a snapshot entry is a symlink or changes while being read.
pub async fn import_python_voices(
    source: &Path,
    destination: &Path,
    consent_attested: bool,
) -> io::Result<usize> {
    if !consent_attested {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Consent for every imported voice must be attested",
        ));
    }
    let source = source.to_owned();
    let destination = destination.to_owned();
    tokio::task::spawn_blocking(move || import(&source, &destination))
        .await
        .map_err(io::Error::other)?
}

fn import(source: &Path, destination: &Path) -> io::Result<usize> {
    if !fs::symlink_metadata(source)?.is_dir() {
        return Err(invalid(
            "Expected a Python voices snapshot directory, not a symlink",
        ));
    }
    let source_dir = File::from(open(source, directory_flags(), Mode::empty())?);
    let source_root = source.canonicalize()?;
    let opened = source_dir.metadata()?;
    let resolved = fs::metadata(&source_root)?;
    if (opened.dev(), opened.ino()) != (resolved.dev(), resolved.ino()) {
        return Err(invalid("Snapshot changed while being opened"));
    }
    let directories = snapshot_directories(&source_root)?;
    let target = match fs::symlink_metadata(destination) {
        Ok(metadata) if metadata.is_dir() => destination.canonicalize()?,
        Ok(_) => return Err(invalid("Expected a destination directory, not a symlink")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let parent = destination
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            parent.canonicalize()?.join(
                destination
                    .file_name()
                    .ok_or_else(|| invalid("Expected a separate destination directory"))?,
            )
        }
        Err(error) => return Err(error),
    };
    if target.starts_with(&source_root) || source_root.starts_with(&target) {
        return Err(invalid(
            "The destination must be separate from the Python snapshot",
        ));
    }
    let store = Store::open(&target)?;
    let mut connection = store
        .lock()
        .map_err(|_| io::Error::other("Voice store is unavailable"))?;
    let transaction = connection
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(io::Error::other)?;
    let mut imported = 0;
    for id in directories {
        if import_voice(&transaction, &id, &source_dir)
            .map_err(|error| io::Error::new(error.kind(), format!("Python voice {id}: {error}")))?
        {
            imported += 1;
        }
    }
    transaction.commit().map_err(io::Error::other)?;
    Ok(imported)
}

fn directory_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}

fn snapshot_directories(source: &Path) -> io::Result<Vec<String>> {
    let mut directories = Vec::new();
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_file() {
            continue;
        }
        let name = entry.file_name();
        let id = name
            .to_str()
            .filter(|name| legacy_id(name))
            .ok_or_else(|| invalid("Snapshot contains a directory without a Python voice ID"))?;
        if !kind.is_dir() {
            return Err(invalid("Snapshot voice directories must not be symlinks"));
        }
        if directories.len() >= MAX_VOICES as usize {
            return Err(invalid("Python snapshot contains more than 128 voices"));
        }
        directories.push(id.to_owned());
    }
    directories.sort_unstable();
    Ok(directories)
}

fn import_voice(connection: &rusqlite::Connection, id: &str, source: &File) -> io::Result<bool> {
    let directory = File::from(openat(source, id, directory_flags(), Mode::empty())?);
    let metadata: LegacyMetadata =
        serde_json::from_slice(&read_regular(&directory, "metadata.json", MAX_METADATA)?)
            .map_err(|_| invalid("Invalid Python voice metadata"))?;
    if metadata.id != id
        || metadata.name.trim().is_empty()
        || metadata.name.chars().any(char::is_control)
        || metadata.created_at < 0
    {
        return Err(invalid("Invalid Python voice ID, name, or creation time"));
    }
    let wav = read_regular(&directory, "reference.wav", MAX_WAV)?;
    let same = connection.query_row(
        "SELECT name, wav, created_at, language, gender, description, reference_text FROM voices WHERE id = ?1",
        [id],
        |row| Ok(row.get::<_, String>(0)? == metadata.name
            && matches!(row.get_ref(1)?, rusqlite::types::ValueRef::Blob(blob) if blob == wav.as_slice())
            && row.get::<_, i64>(2)? == metadata.created_at
            && row.get::<_, Option<String>>(3)? == metadata.language
            && row.get::<_, Option<String>>(4)? == metadata.gender
            && row.get::<_, Option<String>>(5)? == metadata.description
            && row.get::<_, Option<String>>(6)? == metadata.reference_text),
    );
    match same {
        Ok(true) => return Ok(false),
        Ok(false) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "Voice ID conflicts with the destination store",
            ))
        }
        Err(rusqlite::Error::QueryReturnedNoRows) => (),
        Err(error) => return Err(io::Error::other(error)),
    }
    let prepared = prepare_reference(&wav)?;
    require_capacity(connection, (wav.len() + prepared.len()) as u64).map_err(
        |error| match error {
            Error::Full => invalid("The destination voice store is full"),
            _ => io::Error::other("The destination voice store is unavailable"),
        },
    )?;
    connection.execute(
        "INSERT INTO voices (id, name, created_at, wav, language, gender, description, reference_text, prepared_wav)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        rusqlite::params![id, metadata.name, metadata.created_at, wav, metadata.language, metadata.gender,
            metadata.description, metadata.reference_text, prepared],
    ).map_err(io::Error::other)?;
    Ok(true)
}

fn read_regular(directory: &File, filename: &str, limit: u64) -> io::Result<Vec<u8>> {
    let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
    let file = File::from(openat(directory, filename, flags, Mode::empty())?);
    let opened = file.metadata()?;
    validate_file(&opened, limit)?;
    let mut data = Vec::new();
    file.take(limit + 1).read_to_end(&mut data)?;
    if data.len() as u64 != opened.len() {
        return Err(invalid("Snapshot changed while being read"));
    }
    Ok(data)
}

fn validate_file(metadata: &Metadata, limit: u64) -> io::Result<()> {
    if !metadata.is_file() || metadata.nlink() != 1 || !(1..=limit).contains(&metadata.len()) {
        return Err(invalid(
            "Snapshot files must be nonempty regular files within the import limits",
        ));
    }
    Ok(())
}
