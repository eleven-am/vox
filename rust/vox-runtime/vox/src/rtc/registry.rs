use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use time::{format_description::well_known::Rfc3339, OffsetDateTime};
use tokio::sync::OwnedSemaphorePermit;
use tonic::Status;
use uuid::Uuid;

use super::{ice::Ice, Control};
use crate::grpc::wire;

const ATTACH_TTL: Duration = Duration::from_secs(120);
const MAX_PENDING: usize = 64;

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

pub(super) struct Attachment {
    pub(super) permit: OwnedSemaphorePermit,
    pub(super) browser_events: bool,
    pub(super) media: bool,
}

impl Registry {
    pub(super) fn new(ice: Ice) -> Self {
        Self {
            pending: Mutex::new(HashMap::new()),
            attached: Arc::new(tokio::sync::Semaphore::new(16)),
            ice,
        }
    }

    pub(super) fn create(
        &self,
        control: Control,
        browser_events: Option<bool>,
    ) -> Result<wire::RtcSessionBootstrap, Status> {
        let expires_at = OffsetDateTime::from(SystemTime::now() + ATTACH_TTL)
            .format(&Rfc3339)
            .map_err(|_| Status::internal("could not construct session expiry"))?;
        let session_id = format!("rtc_{}", Uuid::new_v4().simple());
        let ice_servers = self.ice.browser(unix_time()?)?;
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| Status::internal("RTC registry unavailable"))?;
        let now = Instant::now();
        pending.retain(|_, candidate| now < candidate.expires);
        if pending.len() >= MAX_PENDING {
            return Err(Status::resource_exhausted(
                "Too many unattached RTC sessions",
            ));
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

    pub(super) fn attach(&self, id: &str, control: Control) -> Result<Attachment, Status> {
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| Status::internal("RTC registry unavailable"))?;
        pending.retain(|_, candidate| Instant::now() < candidate.expires);
        let session = pending.get(id).ok_or_else(|| {
            Status::not_found("RTC session expired, not found, or already attached")
        })?;
        if session.control != control {
            return Err(Status::failed_precondition(
                "RTC control transport does not match",
            ));
        }
        let browser_events = session.browser_events;
        let permit = self
            .attached
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("RTC call limit reached"))?;
        pending.remove(id);
        Ok(Attachment {
            permit,
            browser_events,
            media: true,
        })
    }

    pub(super) fn attach_pcm(&self) -> Result<Attachment, Status> {
        let permit = self
            .attached
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("Conversation call limit reached"))?;
        Ok(Attachment {
            permit,
            browser_events: false,
            media: false,
        })
    }

    pub(super) fn server_ice(&self) -> Result<Vec<wire::RtcIceServer>, Status> {
        self.ice.server(unix_time()?)
    }
}

fn unix_time() -> Result<u64, Status> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|value| value.as_secs())
        .map_err(|_| Status::internal("invalid system clock"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_creating_transport_can_attach_and_it_can_attach_once() {
        let registry = Registry::new(Ice::default());
        let session = registry.create(Control::PondSocket, Some(false)).unwrap();
        assert_eq!(
            registry
                .attach(&session.session_id, Control::Grpc)
                .err()
                .unwrap()
                .code(),
            tonic::Code::FailedPrecondition
        );
        let attached = registry
            .attach(&session.session_id, Control::PondSocket)
            .unwrap();
        assert!(!attached.browser_events);
        assert_eq!(
            registry
                .attach(&session.session_id, Control::PondSocket)
                .err()
                .unwrap()
                .code(),
            tonic::Code::NotFound
        );
    }
}
