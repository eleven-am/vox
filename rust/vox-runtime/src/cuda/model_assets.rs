//! The model files each engine loads, pinned by the SHA-256 manifests built
//! into Vox, and their verification.

use std::{
    fs::{self, File},
    io,
    path::Path,
};

use sha2::{Digest, Sha256};

/// Parakeet's model files and digests, one `<sha256>  <path>` line each.
pub const PARAKEET_MANIFEST: &str = include_str!("parakeet.sha256");
/// Kokoro's model files and digests, one `<sha256>  <path>` line each.
pub const KOKORO_MANIFEST: &str = include_str!("kokoro.sha256");
/// Chatterbox's model files and digests, one `<sha256>  <path>` line each.
pub const CHATTERBOX_MANIFEST: &str = include_str!("chatterbox.sha256");

/// Every asset listed in `manifest`.
///
/// Panics on a malformed line; the manifests are built into Vox.
pub fn manifest_assets(manifest: &'static str) -> impl Iterator<Item = Asset> {
    manifest.lines().map(|line| {
        let (sha256, filename) = line
            .split_once("  ")
            .expect("valid embedded model manifest");
        Asset::new(filename, sha256)
    })
}

/// The asset named `filename` in `manifest`.
///
/// Panics if the manifest does not list it.
pub fn manifest_asset(manifest: &'static str, filename: &str) -> Asset {
    manifest_assets(manifest)
        .find(|asset| asset.filename() == filename)
        .expect("required asset in the model manifest")
}

/// One model file: its path relative to the model directory and its
/// expected SHA-256 digest.
#[derive(Clone, Copy)]
pub struct Asset {
    filename: &'static str,
    sha256: &'static str,
}

impl Asset {
    const fn new(filename: &'static str, sha256: &'static str) -> Self {
        Self { filename, sha256 }
    }

    /// The file's path relative to the model directory.
    pub fn filename(&self) -> &'static str {
        self.filename
    }

    /// The file's expected lowercase hex SHA-256 digest.
    pub fn sha256(&self) -> &'static str {
        self.sha256
    }

    /// The file's size under `directory`, failing unless it is a nonempty
    /// regular file. The digest is not checked.
    pub fn size(&self, directory: &Path) -> io::Result<u64> {
        let path = directory.join(self.filename);
        let metadata = fs::metadata(path)?;
        if !metadata.is_file() || metadata.len() == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "model asset is not a nonempty file",
            ));
        }
        Ok(metadata.len())
    }

    /// Checks the file under `directory` against its digest and returns its
    /// path as a native string, as [`checked_asset`] does.
    pub fn verify(&self, directory: &Path) -> io::Result<String> {
        checked_asset(&directory.join(self.filename), self.sha256)
    }
}

/// Checks that `path` is a regular file whose SHA-256 digest is
/// `expected_digest`, and returns the path as a string a native library can
/// open.
///
/// Fails if the path is not valid UTF-8 or holds a NUL byte, is not a regular
/// file, cannot be read, or has a different digest.
pub fn checked_asset(path: &Path, expected_digest: &str) -> io::Result<String> {
    let filename = path
        .to_str()
        .filter(|value| !value.contains('\0'))
        .ok_or_else(|| io::Error::other("model asset path is not a valid native string"))?;
    if !fs::metadata(path)?.is_file() {
        return Err(io::Error::other("model asset is not a regular file"));
    }
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    io::copy(&mut file, &mut digest)?;
    if format!("{:x}", digest.finalize()) != expected_digest {
        return Err(io::Error::other(format!(
            "unexpected checksum for {filename}"
        )));
    }
    Ok(filename.into())
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeSet, path::Component};

    use super::*;

    #[test]
    fn bundled_manifests_use_unique_relative_paths_and_sha256_digests() {
        for (manifest, count) in [
            (PARAKEET_MANIFEST, 4),
            (KOKORO_MANIFEST, 3),
            (CHATTERBOX_MANIFEST, 9),
        ] {
            let mut paths = BTreeSet::new();
            for asset in manifest_assets(manifest) {
                assert!(Path::new(asset.filename())
                    .components()
                    .all(|part| matches!(part, Component::Normal(_))));
                assert!(!asset.filename().is_empty() && paths.insert(asset.filename()));
                assert_eq!(asset.sha256().len(), 64);
                assert!(asset
                    .sha256()
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')));
            }
            assert_eq!(paths.len(), count);
        }
    }
}
