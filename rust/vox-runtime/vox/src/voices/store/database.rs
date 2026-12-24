//! Opening the voice database: a private directory and file, never followed
//! through a link, upgraded to the current schema.

use std::{
    fs, io,
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::Path,
    time::Duration,
};

use rusqlite::{Connection, OpenFlags, TransactionBehavior};

/// Opens `directory/voices.sqlite3`, creating the directory (mode 0700) and
/// the file (mode 0600) when missing.
///
/// Fails when either is readable by others, the directory is a symlink, the
/// file is linked, or its schema is newer than this server knows. A database
/// from an earlier schema gains the current columns.
pub(super) fn open(directory: &Path) -> io::Result<Connection> {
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
    if !metadata.is_file() || metadata.nlink() != 1 || metadata.permissions().mode() & 0o077 != 0 {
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
    migrate(&mut connection)?;
    Ok(connection)
}

fn migrate(connection: &mut Connection) -> io::Result<()> {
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
    schema.commit().map_err(io::Error::other)
}
