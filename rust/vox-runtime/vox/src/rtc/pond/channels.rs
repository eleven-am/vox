//! The `/rtc/:id` and `/conversation/:id` channels: attaching one control
//! connection per session, relaying its commands, and delivering its events.

use std::{collections::HashMap, sync::Arc};

use pondsocket::{
    channel::{EventHandler, LeaveHandler},
    EventContext, JoinContext, JoinHandler, LeaveContext,
};
use pondsocket_common::PondAssigns;
use serde_json::{json, Value};
use tokio::{
    sync::{mpsc, Mutex},
    time::timeout,
};

use super::{http_status, socket_owner, SEND_TIMEOUT};
use crate::{
    conversation::Error,
    rtc::{error_outcome, protocol, Call, Control, ControlCommand, ControlEvent, Rtc},
};

/// The control connections attached to one channel kind.
pub(super) struct Routes {
    pub(super) rtc: Arc<Rtc>,
    pub(super) media: bool,
    pub(super) calls: Mutex<HashMap<String, Attached>>,
}

/// The control connection attached to one channel.
pub(super) struct Attached {
    user: String,
    commands: mpsc::Sender<ControlCommand>,
    delivery: Arc<Mutex<()>>,
}

/// Attaches a control connection to its session.
pub(super) struct Join(pub(super) Arc<Routes>);
/// Relays a client command to the attached session.
pub(super) struct Receive(pub(super) Arc<Routes>);
/// Detaches the leaving control connection.
pub(super) struct Leave(pub(super) Arc<Routes>);

#[async_trait::async_trait]
impl JoinHandler for Join {
    async fn call(&self, ctx: &mut JoinContext) -> pondsocket::Result<()> {
        let Some(id) = ctx
            .route
            .param("session_id")
            .filter(|id| id.len() <= 128)
            .map(str::to_owned)
        else {
            return ctx.decline(400, "Invalid session id").await;
        };
        let Some(owner) = socket_owner::of(ctx.transport.as_ref()).await else {
            return ctx.decline(401, "Socket has no owner").await;
        };
        let name = ctx.channel.name.clone();
        let user = ctx.transport.id().to_owned();
        let kind = if self.0.media { "rtc" } else { "conversation" };
        let delivery = Arc::new(Mutex::new(()));
        let mut calls = self.0.calls.lock().await;
        if calls.contains_key(&name) {
            drop(calls);
            return ctx.decline(409, "Control channel already attached").await;
        }
        let call = if self.0.media {
            self.0.rtc.attach(&id, Control::PondSocket, &owner)
        } else {
            self.0
                .rtc
                .registry
                .attach_pcm(&owner)
                .map(|attachment| self.0.rtc.start(&id, attachment))
        };
        let Call {
            commands,
            mut events,
        } = match call {
            Ok(call) => call,
            Err(error) => {
                drop(calls);
                return ctx
                    .decline(http_status(&error).as_u16(), error.message())
                    .await;
            }
        };
        calls.insert(
            name.clone(),
            Attached {
                user: user.clone(),
                commands,
                delivery: delivery.clone(),
            },
        );
        drop(calls);
        let assigns = [
            ("session_id".into(), json!(id)),
            ("kind".into(), json!(kind)),
        ]
        .into_iter()
        .collect::<PondAssigns>();
        if let Err(error) = ctx.accept(assigns).await {
            self.0.remove(&name, &user, &delivery).await;
            return Err(error);
        }
        let routes = self.0.clone();
        let channel = ctx.channel.clone();
        tokio::spawn(async move {
            while let Some(event) = events.recv().await {
                let _delivery = delivery.lock().await;
                if !routes.is_current(&name, &delivery).await {
                    break;
                }
                if matches!(event, ControlEvent::Closed(_)) && !routes.media {
                    break;
                }
                let (event, payload) = protocol::outgoing(event, &id);
                if !matches!(
                    timeout(
                        SEND_TIMEOUT,
                        channel.broadcast_to(event, payload, std::slice::from_ref(&user))
                    )
                    .await,
                    Ok(Ok(()))
                ) {
                    break;
                }
            }
            routes.remove(&name, &user, &delivery).await;
        });
        Ok(())
    }
}

impl Routes {
    async fn is_current(&self, name: &str, delivery: &Arc<Mutex<()>>) -> bool {
        self.calls
            .lock()
            .await
            .get(name)
            .is_some_and(|attached| Arc::ptr_eq(&attached.delivery, delivery))
    }

    async fn remove(&self, name: &str, user: &str, delivery: &Arc<Mutex<()>>) {
        let _delivery = delivery.lock().await;
        let mut calls = self.calls.lock().await;
        if calls.get(name).is_some_and(|attached| {
            attached.user == user && Arc::ptr_eq(&attached.delivery, delivery)
        }) {
            calls.remove(name);
        }
    }
}

#[async_trait::async_trait]
impl LeaveHandler for Leave {
    async fn call(&self, ctx: &mut LeaveContext) -> pondsocket::Result<()> {
        let delivery = self
            .0
            .calls
            .lock()
            .await
            .get(&ctx.channel.name)
            .filter(|attached| attached.user == ctx.user.id)
            .map(|attached| attached.delivery.clone());
        if let Some(delivery) = delivery {
            self.0
                .remove(&ctx.channel.name, &ctx.user.id, &delivery)
                .await;
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl EventHandler for Receive {
    async fn call(&self, ctx: &mut EventContext) -> pondsocket::Result<()> {
        let commands = self
            .0
            .calls
            .lock()
            .await
            .get(&ctx.channel.name)
            .filter(|call| call.user == ctx.user.id)
            .map(|call| call.commands.clone());
        let result: Result<(), Error> = match commands {
            Some(commands) => match protocol::browser_command(
                &ctx.event.event,
                ctx.event.payload.clone(),
                self.0.media,
            ) {
                Ok(command) => match timeout(SEND_TIMEOUT, commands.send(command)).await {
                    Ok(Ok(())) => return Ok(()),
                    Ok(Err(_)) => Err(Error::Closed("Control session is closed".into())),
                    Err(_) => Err(Error::Busy("Control session queue stalled".into())),
                },
                Err(error) => Err(error),
            },
            None => Err(Error::NotFound("Control session is not attached".into())),
        };
        ctx.reply("error", command_error(&result.unwrap_err()))
            .await
    }
}

/// The `error` reply to a command that did not reach its session, coded as
/// every control failure is by [`error_outcome`].
fn command_error(error: &Error) -> Value {
    let (code, recoverable) = error_outcome(error, true);
    json!({"code":code, "message":error.message(), "recoverable":recoverable})
}

#[cfg(test)]
mod tests {
    use super::*;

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
