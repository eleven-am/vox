//! RTC calls live independently of the setup or rescue socket attached to them.

#[cfg(test)]
mod tests;

use std::{collections::HashMap, sync::Arc};

use pondsocket::{
    channel::{EventHandler, LeaveHandler},
    EventContext, JoinContext, JoinHandler, LeaveContext,
};
use tokio::{
    sync::{mpsc, Mutex},
    time::Instant,
};

use super::channels::{self, ChannelKind, ChannelSocket, TERMINAL_RTC_EVENTS};
use crate::{
    access::Owner,
    rtc::{protocol, Call, ControlCommand, ControlEvent, Rtc, SocketControl, SocketPhase},
};

/// The registry of live calls on the RTC channel.
#[derive(Default)]
pub(super) struct RtcCalls {
    calls: Arc<Mutex<HashMap<String, Arc<ActiveCall>>>>,
}

struct ActiveCall {
    owner: String,
    commands: mpsc::Sender<ControlCommand>,
    control: SocketControl,
}

/// The join, command, and leave handlers for the RTC channel.
#[derive(Clone)]
pub(super) struct RtcChannel {
    rtc: Arc<Rtc>,
    calls: Arc<RtcCalls>,
}

impl RtcChannel {
    pub(super) fn new(rtc: Arc<Rtc>) -> Self {
        Self {
            rtc,
            calls: Arc::default(),
        }
    }
}

#[async_trait::async_trait]
impl JoinHandler for RtcChannel {
    async fn call(&self, ctx: &mut JoinContext) -> pondsocket::Result<()> {
        match channels::join_info(ctx).await {
            Ok((id, owner)) => self.calls.join(&self.rtc, ctx, id, owner).await,
            Err((status, detail)) => ctx.decline(status, detail).await,
        }
    }
}

#[async_trait::async_trait]
impl EventHandler for RtcChannel {
    async fn call(&self, ctx: &mut EventContext) -> pondsocket::Result<()> {
        let commands = self.calls.commands(&ctx.channel.name, &ctx.user.id).await;
        channels::receive(ctx, commands, ChannelKind::Rtc).await
    }
}

#[async_trait::async_trait]
impl LeaveHandler for RtcChannel {
    async fn call(&self, ctx: &mut LeaveContext) -> pondsocket::Result<()> {
        self.calls.leave(&ctx.channel.name, &ctx.user.id).await;
        Ok(())
    }
}

impl RtcCalls {
    /// Attaches a setup socket or admits the session creator's rescue socket.
    async fn join(
        &self,
        rtc: &Arc<Rtc>,
        ctx: &mut JoinContext,
        id: String,
        owner: Owner,
    ) -> pondsocket::Result<()> {
        let mut calls = self.calls.lock().await;
        if let Some(call) = calls.get(&id).cloned() {
            drop(calls);
            return call.rescue(ctx, &id, &owner).await;
        }
        let control = SocketControl::new(ChannelSocket::from_join(ctx));
        let Call { commands, events } = match rtc.attach_pond(&id, &owner, control.clone()) {
            Ok(call) => call,
            Err(error) => return channels::decline_error(ctx, &error).await,
        };
        let call = Arc::new(ActiveCall {
            owner: owner.subject.clone(),
            commands,
            control,
        });
        calls.insert(id.clone(), call.clone());
        drop(calls);
        if let Err(error) = channels::accept(ctx, &id, &owner, ChannelKind::Rtc).await {
            call.control.end();
            self.calls.lock().await.remove(&id);
            return Err(error);
        }
        let calls = self.calls.clone();
        tokio::spawn(async move {
            call.deliver(&id, events).await;
            call.control.end();
            if let Some(socket) = call.control.socket() {
                call.control.detach(socket.user());
                socket.close().await;
            }
            calls.lock().await.remove(&id);
        });
        Ok(())
    }

    /// Returns commands only to the admitted socket attached to this channel.
    async fn commands(&self, channel: &str, user: &str) -> Option<mpsc::Sender<ControlCommand>> {
        let call = self.find(channel).await?;
        if call.control.phase() == SocketPhase::Ended {
            return None;
        }
        call.control
            .socket()
            .filter(|socket| socket.user() == user)?;
        Some(call.commands.clone())
    }

    /// Releases the leaving transport's attachment if it is still current.
    async fn leave(&self, channel: &str, user: &str) {
        if let Some(call) = self.find(channel).await {
            call.control.detach(user);
        }
    }

    async fn find(&self, channel: &str) -> Option<Arc<ActiveCall>> {
        let id = channel.strip_prefix("/rtc/")?;
        self.calls.lock().await.get(id).cloned()
    }
}

impl ActiveCall {
    async fn rescue(
        &self,
        ctx: &mut JoinContext,
        id: &str,
        owner: &Owner,
    ) -> pondsocket::Result<()> {
        if self.owner != owner.subject {
            return ctx.decline(404, "RTC session not found").await;
        }
        let socket = ChannelSocket::from_join(ctx);
        if !self.control.reserve(socket.clone(), Instant::now()) {
            return if self.control.phase() == SocketPhase::Ended {
                ctx.decline(404, "RTC session not found").await
            } else {
                ctx.decline(409, "RTC session is not ready for rescue")
                    .await
            };
        }
        if let Err(error) = channels::accept(ctx, id, owner, ChannelKind::Rtc).await {
            self.control.detach(socket.user());
            return Err(error);
        }
        if !self.control.confirm(socket.user()) {
            self.control.detach(socket.user());
            socket.close().await;
        }
        Ok(())
    }

    async fn deliver(&self, id: &str, mut events: mpsc::Receiver<ControlEvent>) {
        while let Some(event) = events.recv().await {
            let Some(socket) = self.control.socket() else {
                continue;
            };
            let (name, payload) = protocol::outgoing(event, id);
            let terminal = TERMINAL_RTC_EVENTS.contains(&name);
            let sent = if terminal {
                socket.deliver_final(id, name, payload).await
            } else {
                socket.deliver_normal(name, payload).await
            };
            if terminal || !sent {
                self.control.detach(socket.user());
            }
            if !sent {
                socket.close().await;
            }
        }
    }
}
