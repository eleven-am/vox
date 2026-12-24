//! Bootstrapped RTC sessions awaiting their control connection, and the
//! limit on attached sessions.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use time::{format_description::well_known::Rfc3339, OffsetDateTime};
use tokio::sync::OwnedSemaphorePermit;
use uuid::Uuid;

use super::{ice::Ice, Control};
use crate::{conversation::Error, grpc::wire};

const ATTACH_TTL: Duration = Duration::from_secs(120);
const MAX_PENDING: usize = 64;

/// Bootstrapped sessions waiting for their control connection, and the
/// limit of 16 attached sessions.
pub(super) struct Registry {
    pending: Mutex<HashMap<String, Pending>>,
    attached: Arc<tokio::sync::Semaphore>,
    ice: Ice,
}

struct Pending {
    expires: Instant,
    control: Control,
    browser_events: bool,
}

/// An attached session: its call slot and how it was bootstrapped.
pub(super) struct Attachment {
    /// The call slot, released when the session ends.
    pub(super) permit: OwnedSemaphorePermit,
    /// Whether the data channel carries browser events.
    pub(super) browser_events: bool,
    /// Whether this is an RTC session rather than a PCM conversation.
    pub(super) media: bool,
}

impl Registry {
    /// An empty registry using `ice` for bootstrap and peers.
    pub(super) fn new(ice: Ice) -> Self {
        Self {
            pending: Mutex::new(HashMap::new()),
            attached: Arc::new(tokio::sync::Semaphore::new(16)),
            ice,
        }
    }

    /// Bootstraps an RTC session for `control` that must be attached within
    /// two minutes; at most 64 may wait at once.
    pub(super) fn create(
        &self,
        control: Control,
        browser_events: Option<bool>,
    ) -> Result<wire::RtcSessionBootstrap, Error> {
        let expires_at = OffsetDateTime::from(SystemTime::now() + ATTACH_TTL)
            .format(&Rfc3339)
            .map_err(|_| Error::Internal("could not construct session expiry".into()))?;
        let session_id = format!("rtc_{}", Uuid::new_v4().simple());
        let ice_servers = self.ice.browser(unix_time()?)?;
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| Error::Internal("RTC registry unavailable".into()))?;
        let now = Instant::now();
        pending.retain(|_, candidate| now < candidate.expires);
        if pending.len() >= MAX_PENDING {
            return Err(Error::Busy("Too many unattached RTC sessions".into()));
        }
        pending.insert(
            session_id.clone(),
            Pending {
                expires: now + ATTACH_TTL,
                control,
                browser_events: browser_events.unwrap_or(true),
            },
        );
        Ok(wire::RtcSessionBootstrap {
            session_id,
            expires_at,
            ice_servers,
            attach_ttl_seconds: ATTACH_TTL.as_secs() as u32,
        })
    }

    /// Attaches a bootstrapped RTC session over the transport it was created
    /// for, taking a call slot.
    pub(super) fn attach(&self, id: &str, control: Control) -> Result<Attachment, Error> {
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| Error::Internal("RTC registry unavailable".into()))?;
        pending.retain(|_, candidate| Instant::now() < candidate.expires);
        let session = pending.get(id).ok_or_else(|| {
            Error::NotFound("RTC session expired, not found, or already attached".into())
        })?;
        if session.control != control {
            return Err(Error::Conflict(
                "RTC control transport does not match".into(),
            ));
        }
        let browser_events = session.browser_events;
        let permit = self
            .attached
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Busy("RTC call limit reached".into()))?;
        pending.remove(id);
        Ok(Attachment {
            permit,
            browser_events,
            media: true,
        })
    }

    /// Takes a call slot for a PCM conversation, which needs no bootstrap.
    pub(super) fn attach_pcm(&self) -> Result<Attachment, Error> {
        let permit = self
            .attached
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Busy("Conversation call limit reached".into()))?;
        Ok(Attachment {
            permit,
            browser_events: false,
            media: false,
        })
    }

    /// The ICE servers for a server peer created now.
    pub(super) fn server_ice(&self) -> Result<Vec<wire::RtcIceServer>, Error> {
        self.ice.server(unix_time()?)
    }
}

fn unix_time() -> Result<u64, Error> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|value| value.as_secs())
        .map_err(|_| Error::Internal("invalid system clock".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_creating_transport_can_attach_and_it_can_attach_once() {
        let registry = Registry::new(Ice::default());
        let session = registry.create(Control::PondSocket, Some(false)).unwrap();
        assert!(matches!(
            registry.attach(&session.session_id, Control::Grpc),
            Err(Error::Conflict(_))
        ));
        let attached = registry
            .attach(&session.session_id, Control::PondSocket)
            .unwrap();
        assert!(!attached.browser_events);
        assert!(matches!(
            registry.attach(&session.session_id, Control::PondSocket),
            Err(Error::NotFound(_))
        ));
    }
}
