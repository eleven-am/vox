//! The rule that saved voices are stored only for callers who are checked.

use super::Access;

impl Access {
    /// Whether saved voices may be stored: only when callers must present an
    /// ISIS identity. `vox serve` asks while reading its configuration, and
    /// the HTTP and gRPC servers re-check what they were built with, so no
    /// request ever re-decides it.
    pub fn may_store_voices(&self) -> bool {
        self.is_enforced()
    }

    /// Fails unless voice storage is off (`configured` is false) or
    /// [`Access::may_store_voices`] holds.
    pub fn check_voice_storage(&self, configured: bool) -> Result<(), &'static str> {
        if configured && !self.may_store_voices() {
            Err("Voice storage requires ISIS (VOX_ISIS_AUDIENCE)")
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::testing::FakeIsis;

    #[test]
    fn voice_storage_needs_an_enforced_identity() {
        assert!(!Access::open().may_store_voices());
        assert!(Access::open().check_voice_storage(false).is_ok());
        assert_eq!(
            Access::open().check_voice_storage(true),
            Err("Voice storage requires ISIS (VOX_ISIS_AUDIENCE)")
        );
    }

    #[tokio::test]
    async fn voice_storage_is_allowed_behind_isis() {
        let isis = FakeIsis::new().await;
        assert!(isis.access.may_store_voices());
        assert!(isis.access.check_voice_storage(true).is_ok());
    }
}
