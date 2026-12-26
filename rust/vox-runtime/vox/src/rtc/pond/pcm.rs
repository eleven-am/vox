//! Control sockets for PCM conversations, scoped by subject and channel.

use std::sync::Arc;

use pondsocket::{
    channel::{EventHandler, LeaveHandler},
    EventContext, JoinContext, JoinHandler, LeaveContext,
};
use tokio::sync::Mutex;

use super::{
    calls::{Attached, CallKey, Calls},
    channels::{self, ChannelKind, ChannelSocket},
};
use crate::rtc::{protocol, Call, ControlEvent, Rtc};

struct JoinRefusal {
    status: u16,
    message: &'static str,
}

const ALREADY_ATTACHED: JoinRefusal = JoinRefusal {
    status: 409,
    message: "Control channel already attached",
};

/// The join, command, and leave handlers for the PCM conversation channel.
#[derive(Clone)]
pub(super) struct PcmChannel {
    rtc: Arc<Rtc>,
    calls: Arc<Calls>,
}

impl PcmChannel {
    pub(super) fn new(rtc: Arc<Rtc>) -> Self {
        Self {
            rtc,
            calls: Arc::default(),
        }
    }
}

#[async_trait::async_trait]
impl JoinHandler for PcmChannel {
    async fn call(&self, ctx: &mut JoinContext) -> pondsocket::Result<()> {
        let (id, owner) = match channels::join_info(ctx).await {
            Ok(join) => join,
            Err((status, detail)) => return ctx.decline(status, detail).await,
        };
        let key = CallKey {
            subject: owner.subject.clone(),
            channel: ctx.channel.name.clone(),
        };
        if self.calls.contains(&key).await {
            return ctx
                .decline(ALREADY_ATTACHED.status, ALREADY_ATTACHED.message)
                .await;
        }
        let attachment = match self.rtc.registry.attach_pcm(&owner) {
            Ok(attachment) => attachment,
            Err(error) => return channels::decline_error(ctx, &error).await,
        };
        let Call {
            commands,
            mut events,
        } = self.rtc.start_session(&id, attachment, None);
        let socket = ChannelSocket::from_join(ctx);
        let user = socket.user().to_owned();
        let delivery = Arc::new(Mutex::new(()));
        let attached = Attached {
            user: user.clone(),
            commands,
            delivery: delivery.clone(),
        };
        if self.calls.attach(key.clone(), attached).await.is_err() {
            return ctx
                .decline(ALREADY_ATTACHED.status, ALREADY_ATTACHED.message)
                .await;
        }
        if let Err(error) = channels::accept(ctx, &id, &owner, ChannelKind::Conversation).await {
            self.calls.remove(&key, &user, &delivery).await;
            return Err(error);
        }
        let calls = self.calls.clone();
        tokio::spawn(async move {
            while let Some(event) = events.recv().await {
                let _delivery = delivery.lock().await;
                if !calls.is_current(&key, &delivery).await
                    || matches!(event, ControlEvent::Closed(_))
                {
                    break;
                }
                let (name, payload) = protocol::outgoing(event, &id);
                if !socket.deliver_normal(name, payload).await {
                    break;
                }
            }
            calls.remove(&key, &user, &delivery).await;
        });
        Ok(())
    }
}

#[async_trait::async_trait]
impl EventHandler for PcmChannel {
    async fn call(&self, ctx: &mut EventContext) -> pondsocket::Result<()> {
        let commands = self.calls.commands_of(&ctx.channel.name, &ctx.user).await;
        channels::receive(ctx, commands, ChannelKind::Conversation).await
    }
}

#[async_trait::async_trait]
impl LeaveHandler for PcmChannel {
    async fn call(&self, ctx: &mut LeaveContext) -> pondsocket::Result<()> {
        self.calls.detach(&ctx.channel.name, &ctx.user).await;
        Ok(())
    }
}
