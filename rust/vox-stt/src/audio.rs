use std::{fs::File, io, path::Path};

use sha2::{Digest, Sha256};

use crate::{Error, Result};

pub(crate) fn checked_asset(path: &Path, expected_digest: &str) -> Result<String> {
    let path = path
        .to_str()
        .filter(|value| !value.contains('\0'))
        .ok_or(Error::Configuration(
            "model asset path is not a valid native string",
        ))?;
    let mut file = File::open(path).map_err(Error::Resource)?;
    if !file.metadata().map_err(Error::Resource)?.is_file() {
        return Err(Error::Configuration("model asset is not a regular file"));
    }
    let mut digest = Sha256::new();
    io::copy(&mut file, &mut digest).map_err(Error::Resource)?;
    if format!("{:x}", digest.finalize()) != expected_digest {
        return Err(Error::Model(format!("unexpected checksum for {path}")));
    }
    Ok(path.to_string())
}
