//! Shared PondSocket admission, control replies, and event delivery.

use std::sync::Arc;

use pondsocket::{
    channel::OutgoingHandler, Channel, EventContext, JoinContext, OutgoingContext, Transport,
};
use serde_json::{json, Value};
use tokio::{sync::mpsc, time::timeout};
use uuid::Uuid;

use super::{calls::SUBJECT_ASSIGN, http_status, socket_owner, SEND_TIMEOUT};
use crate::{
    access::Owner,
    conversation::Error,
    rtc::{error_outcome, protocol, ControlCommand, ControlEvent},
};

const RTC_EVENT_PREFIX: &str = "vox.rtc.delivery:";
const RTC_FINAL_PREFIX: &str = "vox.rtc.final:";

pub(super) enum RtcDelivery {
    Sent,
    Closed,
    Failed,
}

/// Routes RTC events through the recipient worker while keeping their broadcast envelope.
pub(super) struct RtcOutgoing;

#[async_trait::async_trait]
impl OutgoingHandler for RtcOutgoing {
    async fn call(&self, ctx: &mut OutgoingContext) -> pondsocket::Result<()> {
        let prefix = if ctx.event.event.starts_with(RTC_FINAL_PREFIX) {
            RTC_FINAL_PREFIX
        } else {
            RTC_EVENT_PREFIX
        };
        let Some(event) = ctx.event.event.strip_prefix(prefix) else {
            return Ok(());
        };
        ctx.event.event = event.to_owned();
        ctx.event.action = "BROADCAST".into();
        ctx.event.recipients.push(ctx.user.id.clone());
        if prefix == RTC_FINAL_PREFIX {
            ctx.block();
            ctx.transport.send_event(ctx.event.clone()).await?;
            ctx.transport.close().await?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) enum ChannelKind {
    Rtc,
    Conversation,
}

/// The exact transport and channel of one accepted or reserved socket join.
#[derive(Clone)]
pub(in crate::rtc) struct ChannelSocket {
    channel: Arc<Channel>,
    transport: Arc<dyn Transport>,
}

impl ChannelSocket {
    pub(super) fn from_join(ctx: &JoinContext) -> Self {
        Self {
            channel: ctx.channel.clone(),
            transport: ctx.transport.clone(),
        }
    }

    #[cfg(test)]
    pub(in crate::rtc) fn for_test(user: &str) -> Self {
        let channel = Channel::new(pondsocket::channel::ChannelConfig {
            name: "/rtc/test".into(),
            endpoint_path: "/".into(),
            options: Default::default(),
            pubsub: None,
            event_handlers: Vec::new(),
            outgoing_handlers: Vec::new(),
            leave_handler: None,
            lobby: Default::default(),
        });
        let transport = Arc::new(pondsocket::MemoryTransport::new(user, Default::default()));
        Self { channel, transport }
    }

    /// Identifies this attachment even if another socket joins the same channel.
    pub(in crate::rtc) fn user(&self) -> &str {
        self.transport.id()
    }

    pub(super) async fn broadcast(&self, id: &str, event: ControlEvent) -> bool {
        let (name, payload) = protocol::outgoing(event, id);
        let user = self.user().to_owned();
        matches!(
            timeout(
                SEND_TIMEOUT,
                self.channel
                    .broadcast_to(name, payload, std::slice::from_ref(&user))
            )
            .await,
            Ok(Ok(()))
        )
    }

    /// Waits for the recipient worker to queue the event on the socket writer.
    pub(super) async fn send_rtc(&self, id: &str, event: ControlEvent) -> RtcDelivery {
        let terminal = matches!(event, ControlEvent::SocketReady | ControlEvent::Closed(_));
        let prefix = if terminal {
            RTC_FINAL_PREFIX
        } else {
            RTC_EVENT_PREFIX
        };
        let (name, payload) = protocol::outgoing(event, id);
        let event = format!("{prefix}{name}");
        let user = self.user().to_owned();
        let request_id = Uuid::new_v4().to_string();
        match timeout(
            SEND_TIMEOUT,
            self.channel
                .send_system(&event, payload, &request_id, &[user]),
        )
        .await
        {
            Ok(Ok(())) if terminal => RtcDelivery::Closed,
            Ok(Ok(())) => RtcDelivery::Sent,
            _ => RtcDelivery::Failed,
        }
    }

    pub(super) async fn close(&self) {
        let _ = timeout(SEND_TIMEOUT, self.transport.close()).await;
    }
}

pub(super) async fn join_info(ctx: &JoinContext) -> Result<(String, Owner), (u16, &'static str)> {
    let id = ctx
        .route
        .param("session_id")
        .filter(|id| id.len() <= 128)
        .ok_or((400, "Invalid session id"))?
        .to_owned();
    let owner = socket_owner::of(ctx.transport.as_ref())
        .await
        .ok_or((401, "Socket has no owner"))?;
    Ok((id, owner))
}

pub(super) async fn decline_error(ctx: &mut JoinContext, error: &Error) -> pondsocket::Result<()> {
    ctx.decline(http_status(error).as_u16(), error.message())
        .await
}

pub(super) async fn accept(
    ctx: &mut JoinContext,
    id: &str,
    owner: &Owner,
    kind: ChannelKind,
) -> pondsocket::Result<()> {
    let kind = match kind {
        ChannelKind::Rtc => "rtc",
        ChannelKind::Conversation => "conversation",
    };
    ctx.accept(
        [
            ("session_id".into(), json!(id)),
            ("kind".into(), json!(kind)),
            (SUBJECT_ASSIGN.into(), json!(owner.subject)),
        ]
        .into_iter()
        .collect(),
    )
    .await?;
    Ok(())
}

pub(super) async fn receive(
    ctx: &mut EventContext,
    commands: Option<mpsc::Sender<ControlCommand>>,
    kind: ChannelKind,
) -> pondsocket::Result<()> {
    let error = match commands {
        Some(commands) => match protocol::browser_command(
            &ctx.event.event,
            ctx.event.payload.clone(),
            matches!(kind, ChannelKind::Rtc),
        ) {
            Ok(command) => match timeout(SEND_TIMEOUT, commands.send(command)).await {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(_)) => Error::Closed("Control session is closed".into()),
                Err(_) => Error::Busy("Control session queue stalled".into()),
            },
            Err(error) => error,
        },
        None => Error::NotFound("Control session is not attached".into()),
    };
    ctx.reply("error", command_error(&error)).await
}

fn command_error(error: &Error) -> Value {
    let (code, recoverable) = error_outcome(error, true);
    json!({"code":code, "message":error.message(), "recoverable":recoverable})
}

#[cfg(test)]
mod tests {
    use super::*;

    use pondsocket::{
        channel::{ChannelConfig, OutgoingRegistration},
        MemoryTransport,
    };
    use tokio::sync::Notify;

    #[derive(Default)]
    struct BlockEarlierReply {
        entered: Notify,
        release: Notify,
    }

    #[async_trait::async_trait]
    impl OutgoingHandler for BlockEarlierReply {
        async fn call(&self, ctx: &mut OutgoingContext) -> pondsocket::Result<()> {
            if ctx.event.event == "error" {
                self.entered.notify_one();
                self.release.notified().await;
            }
            RtcOutgoing.call(ctx).await
        }
    }

    #[tokio::test]
    async fn a_terminal_rtc_event_cannot_overtake_a_queued_channel_reply() {
        let earlier = Arc::new(BlockEarlierReply::default());
        let channel = Channel::new(ChannelConfig {
            name: "/rtc/test".into(),
            endpoint_path: "/".into(),
            options: Default::default(),
            pubsub: None,
            event_handlers: Vec::new(),
            outgoing_handlers: vec![OutgoingRegistration {
                pattern: "*".into(),
                handler: earlier.clone(),
            }],
            leave_handler: None,
            lobby: Default::default(),
        });
        channel.start().await.unwrap();
        let transport = Arc::new(MemoryTransport::new("browser", Default::default()));
        channel.add_user(transport.clone()).await.unwrap();
        let socket = ChannelSocket {
            channel: channel.clone(),
            transport: transport.clone(),
        };
        let reply = tokio::spawn(async move {
            channel
                .send_system("error", json!({}), "request", &["browser".into()])
                .await
                .unwrap();
        });
        earlier.entered.notified().await;
        let terminal = socket.send_rtc("test", ControlEvent::Closed("finished".into()));
        tokio::pin!(terminal);
        assert!(futures_util::poll!(&mut terminal).is_pending());
        assert!(transport.is_active().await);
        earlier.release.notify_one();

        reply.await.unwrap();
        assert!(matches!(terminal.await, RtcDelivery::Closed));
        assert!(!transport.is_active().await);
        let first = transport.recv().await.unwrap();
        let last = transport.recv().await.unwrap();
        assert_eq!(
            (first.action.as_str(), first.event.as_str()),
            ("SYSTEM", "error")
        );
        assert_eq!(
            (last.action.as_str(), last.event.as_str()),
            ("BROADCAST", "rtc.session.closed")
        );
        socket.channel.close().await.unwrap();
    }

    #[test]
    fn a_command_for_a_closed_session_reports_the_session_failed() {
        let reply = command_error(&Error::Closed("Control session is closed".into()));
        assert_eq!(
            reply,
            json!({"code":"session_failed","message":"Control session is closed","recoverable":false})
        );
        let reply = command_error(&Error::Busy("Control session queue stalled".into()));
        assert_eq!(
            (reply["code"].as_str(), reply["recoverable"].as_bool()),
            (Some("command_failed"), Some(true))
        );
    }
}
