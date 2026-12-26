//! Signing-key readiness and startup reporting.

use std::time::Duration;

use super::{Access, Mode};

const KEYS_PROBE: Duration = Duration::from_millis(250);

/// Whether ISIS's signing keys are loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keys {
    /// Credentials can be checked, or no credential is required.
    Loaded,
    /// Gated calls answer 503 until the keys load.
    NotLoaded,
}

impl Keys {
    /// What a health body says about the keys; `None` when they are loaded.
    pub fn detail(self) -> Option<&'static str> {
        (self == Self::NotLoaded).then_some("isis keys not loaded")
    }
}

impl Access {
    /// Whether ISIS's keys are loaded, trying to load them when they are not.
    /// A server that requires no identity always reports them loaded.
    pub async fn keys(&self) -> Keys {
        let Mode::Isis { issuer, .. } = &*self.mode else {
            return Keys::Loaded;
        };
        match tokio::time::timeout(KEYS_PROBE, issuer.ready()).await {
            Ok(Ok(())) => Keys::Loaded,
            _ => Keys::NotLoaded,
        }
    }

    /// Logs whether ISIS's keys can be fetched, once, without waiting for
    /// them: gated calls answer 503 until they load.
    pub async fn announce(&self) {
        let Mode::Isis { issuer, .. } = &*self.mode else {
            tracing::info!("Serving without authentication on a loopback address");
            return;
        };
        match issuer.ready().await {
            Ok(()) => tracing::info!("ISIS keys loaded from {}", issuer.url()),
            Err(error) => tracing::warn!(
                "ISIS keys not loaded from {}: {error}; gated calls answer 503 until they load",
                issuer.url()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::testing::FakeIsis;

    #[tokio::test]
    async fn keys_are_loaded_until_the_issuer_cannot_be_reached() {
        let isis = FakeIsis::new().await;
        assert_eq!(isis.access.keys().await, Keys::Loaded);
        assert_eq!(Access::open().keys().await, Keys::Loaded);
        let unloaded = isis.unloaded();
        assert_eq!(unloaded.keys().await, Keys::NotLoaded);
        assert_eq!(Keys::NotLoaded.detail(), Some("isis keys not loaded"));
        assert_eq!(Keys::Loaded.detail(), None);
    }
}
