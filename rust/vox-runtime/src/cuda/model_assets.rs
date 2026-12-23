use std::{fs, io, path::Path};

use super::checked_asset;

pub const PARAKEET_MANIFEST: &str = include_str!("parakeet.sha256");
pub const KOKORO_MANIFEST: &str = include_str!("kokoro.sha256");
pub const CHATTERBOX_MANIFEST: &str = include_str!("chatterbox.sha256");

pub fn manifest_assets(manifest: &'static str) -> impl Iterator<Item = Asset> {
    manifest.lines().map(|line| {
        let (sha256, filename) = line
            .split_once("  ")
            .expect("valid embedded model manifest");
        Asset::new(filename, sha256)
    })
}

pub fn manifest_asset(manifest: &'static str, filename: &str) -> Asset {
    manifest_assets(manifest)
        .find(|asset| asset.filename() == filename)
        .expect("required asset in the model manifest")
}

#[derive(Clone, Copy)]
pub struct Asset {
    filename: &'static str,
    sha256: &'static str,
}

impl Asset {
    const fn new(filename: &'static str, sha256: &'static str) -> Self {
        Self { filename, sha256 }
    }

    pub fn filename(&self) -> &'static str {
        self.filename
    }

    pub fn sha256(&self) -> &'static str {
        self.sha256
    }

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

    pub fn verify(&self, directory: &Path) -> io::Result<String> {
        checked_asset(&directory.join(self.filename), self.sha256)
    }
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
