//! RTC calls live independently of the setup or rescue socket attached to them.

use std::{collections::HashMap, sync::Arc};

use pondsocket::{Channel, JoinContext, Transport};
use serde_json::json;
use tokio::{
    sync::{mpsc, watch, Mutex},
    time::{timeout, Instant},
};

use super::{calls::SUBJECT_ASSIGN, http_status, SEND_TIMEOUT};
use crate::{
    access::Owner,
    rtc::{protocol, Call, ControlCommand, ControlEvent, Rtc, SocketPhase},
};

#[derive(Default)]
pub(super) struct RtcCalls {
    calls: Arc<Mutex<HashMap<String, Arc<ActiveCall>>>>,
}

struct ActiveCall {
    owner: String,
    commands: mpsc::Sender<ControlCommand>,
    phase: watch::Receiver<SocketPhase>,
    attached: watch::Sender<bool>,
    socket: Mutex<Option<Socket>>,
}

#[derive(Clone)]
struct Socket {
    channel: Arc<Channel>,
    transport: Arc<dyn Transport>,
}

impl RtcCalls {
    pub(super) async fn join(
        &self,
        rtc: &Arc<Rtc>,
        ctx: &mut JoinContext,
        id: String,
        owner: Owner,
    ) -> pondsocket::Result<()> {
        let mut calls = self.calls.lock().await;
        let current = calls.get(&id).cloned();
        if let Some(call) = current {
            drop(calls);
            let mut socket = call.socket.lock().await;
            if let Err((status, detail)) =
                call.admit_rescue(&owner, Instant::now(), socket.is_some())
            {
                drop(socket);
                return ctx.decline(status, detail).await;
            }
            Self::accept(ctx, &id, &owner).await?;
            *socket = Some(Socket::from_join(ctx));
            call.attached.send_replace(true);
            return Ok(());
        }
        let (attached, observed) = watch::channel(true);
        let (Call { commands, events }, phase) = match rtc.attach_pond(&id, &owner, observed) {
            Ok(call) => call,
            Err(error) => {
                return ctx
                    .decline(http_status(&error).as_u16(), error.message())
                    .await
            }
        };
        let call = Arc::new(ActiveCall {
            owner: owner.subject.clone(),
            commands,
            phase,
            attached,
            socket: Mutex::new(Some(Socket::from_join(ctx))),
        });
        calls.insert(id.clone(), call.clone());
        drop(calls);
        if let Err(error) = Self::accept(ctx, &id, &owner).await {
            self.calls.lock().await.remove(&id);
            return Err(error);
        }
        let calls = self.calls.clone();
        tokio::spawn(async move {
            call.deliver(&id, events).await;
            calls.lock().await.remove(&id);
        });
        Ok(())
    }

    async fn accept(ctx: &mut JoinContext, id: &str, owner: &Owner) -> pondsocket::Result<()> {
        ctx.accept(
            [
                ("session_id".into(), json!(id)),
                ("kind".into(), json!("rtc")),
                (SUBJECT_ASSIGN.into(), json!(owner.subject)),
            ]
            .into_iter()
            .collect(),
        )
        .await?;
        Ok(())
    }

    pub(super) async fn commands(
        &self,
        channel: &str,
        user: &str,
    ) -> Option<mpsc::Sender<ControlCommand>> {
        let call = self.find(channel).await?;
        let socket = call.socket.lock().await;
        socket
            .as_ref()
            .filter(|socket| socket.transport.id() == user)?;
        Some(call.commands.clone())
    }

    pub(super) async fn leave(&self, channel: &str, user: &str) {
        if let Some(call) = self.find(channel).await {
            call.detach(user).await;
        }
    }

    async fn find(&self, channel: &str) -> Option<Arc<ActiveCall>> {
        let id = channel.strip_prefix("/rtc/")?;
        self.calls.lock().await.get(id).cloned()
    }
}

impl Socket {
    fn from_join(ctx: &JoinContext) -> Self {
        Self {
            channel: ctx.channel.clone(),
            transport: ctx.transport.clone(),
        }
    }
}

impl ActiveCall {
    fn admit_rescue(
        &self,
        owner: &Owner,
        now: Instant,
        attached: bool,
    ) -> Result<(), (u16, &'static str)> {
        if self.owner != owner.subject {
            return Err((404, "RTC session not found"));
        }
        if attached || !self.phase.borrow().can_rescue(now) {
            return Err((409, "RTC session is not ready for rescue"));
        }
        Ok(())
    }

    async fn detach(&self, user: &str) {
        let mut socket = self.socket.lock().await;
        if socket
            .as_ref()
            .is_some_and(|socket| socket.transport.id() == user)
        {
            socket.take();
            self.attached.send_replace(false);
        }
    }

    async fn deliver(&self, id: &str, mut events: mpsc::Receiver<ControlEvent>) {
        while let Some(event) = events.recv().await {
            let Some(socket) = self.socket.lock().await.clone() else {
                continue;
            };
            let ready = matches!(event, ControlEvent::SocketReady);
            let (name, payload) = protocol::outgoing(event, id);
            let user = socket.transport.id().to_owned();
            let delivered = timeout(
                SEND_TIMEOUT,
                socket
                    .channel
                    .broadcast_to(name, payload, std::slice::from_ref(&user)),
            )
            .await;
            if ready || !matches!(delivered, Ok(Ok(()))) {
                self.detach(&user).await;
                let _ = timeout(SEND_TIMEOUT, socket.transport.close()).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[tokio::test(start_paused = true)]
    async fn rescue_requires_the_original_owner_and_an_unoccupied_live_window() {
        let owner = Owner {
            subject: "alice".into(),
        };
        let other = Owner {
            subject: "bob".into(),
        };
        let now = Instant::now();
        let deadline = now + Duration::from_secs(15);
        let (phase, observed) = watch::channel(SocketPhase::Setup);
        let (commands, _input) = mpsc::channel(1);
        let call = ActiveCall {
            owner: owner.subject.clone(),
            commands,
            phase: observed,
            attached: watch::channel(false).0,
            socket: Mutex::new(None),
        };
        assert_eq!(call.admit_rescue(&owner, now, false).unwrap_err().0, 409);
        phase.send_replace(SocketPhase::Rescue { deadline });
        assert_eq!(call.admit_rescue(&other, now, false).unwrap_err().0, 404);
        assert_eq!(call.admit_rescue(&owner, now, true).unwrap_err().0, 409);
        assert!(call.admit_rescue(&owner, now, false).is_ok());
        tokio::time::advance(Duration::from_secs(15)).await;
        assert_eq!(
            call.admit_rescue(&owner, Instant::now(), false)
                .unwrap_err()
                .0,
            409
        );
    }
}
