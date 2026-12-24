//! Saved-voice IDs: `voice_` and 32 lowercase hex digits, or the eight hex
//! digits of a voice imported from Python Vox.

use super::Error;

/// Whether `id` is a saved-voice ID.
pub(crate) fn valid_id(id: &str) -> bool {
    legacy_id(id)
        || id
            .strip_prefix("voice_")
            .is_some_and(|suffix| hex_id(suffix, 32))
}

/// `id` as an owned voice ID, or [`Error::Missing`] when it is not one.
pub(super) fn voice_id(id: &str) -> Result<String, Error> {
    valid_id(id).then(|| id.to_owned()).ok_or(Error::Missing)
}

/// Whether `id` is a Python Vox voice ID.
pub(super) fn legacy_id(id: &str) -> bool {
    hex_id(id, 8)
}

fn hex_id(id: &str, digits: usize) -> bool {
    id.len() == digits
        && id
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}
