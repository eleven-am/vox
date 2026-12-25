//! The control connections attached to the channels of one kind, one per
//! subject and channel.

use std::{collections::HashMap, sync::Arc};

use pondsocket::User;
use tokio::sync::{mpsc, Mutex};

use crate::rtc::ControlCommand;

/// Whose channel a connection is attached to: the subject that opened the
/// socket and the channel name, such as `/conversation/abc`. Subjects never
/// share or block each other's channel names.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(super) struct CallKey {
    pub(super) subject: String,
    pub(super) channel: String,
}

/// The channel assign that records whose connection joined.
pub(super) const SUBJECT_ASSIGN: &str = "subject";

/// Where the connection of `user` is attached on `channel`; `None` for a
/// connection that joined without recording its subject.
fn call_key(channel: &str, user: &User) -> Option<CallKey> {
    Some(CallKey {
        subject: user.assigns.get(SUBJECT_ASSIGN)?.as_str()?.to_owned(),
        channel: channel.to_owned(),
    })
}

/// The control connection attached to one channel.
#[derive(Debug)]
pub(super) struct Attached {
    pub(super) user: String,
    pub(super) commands: mpsc::Sender<ControlCommand>,
    pub(super) delivery: Arc<Mutex<()>>,
}

/// The attachments of one channel kind.
#[derive(Default)]
pub(super) struct Calls {
    attached: Mutex<HashMap<CallKey, Attached>>,
}

impl Calls {
    /// Whether `key` already has a control connection.
    pub(super) async fn contains(&self, key: &CallKey) -> bool {
        self.attached.lock().await.contains_key(key)
    }

    /// Attaches `attached` to `key`. Fails, returning `attached`, when the
    /// subject already has a connection on that channel.
    pub(super) async fn attach(&self, key: CallKey, attached: Attached) -> Result<(), Attached> {
        let mut calls = self.attached.lock().await;
        if calls.contains_key(&key) {
            return Err(attached);
        }
        calls.insert(key, attached);
        Ok(())
    }

    /// The commands of the connection `user` attached to `key`.
    pub(super) async fn commands(
        &self,
        key: &CallKey,
        user: &str,
    ) -> Option<mpsc::Sender<ControlCommand>> {
        self.attached
            .lock()
            .await
            .get(key)
            .filter(|attached| attached.user == user)
            .map(|attached| attached.commands.clone())
    }

    /// The delivery lock of the connection `user` attached to `key`.
    pub(super) async fn delivery(&self, key: &CallKey, user: &str) -> Option<Arc<Mutex<()>>> {
        self.attached
            .lock()
            .await
            .get(key)
            .filter(|attached| attached.user == user)
            .map(|attached| attached.delivery.clone())
    }

    /// The commands of the session `user` attached to `channel`; `None` when
    /// that connection is not the one attached for its subject.
    pub(super) async fn commands_of(
        &self,
        channel: &str,
        user: &User,
    ) -> Option<mpsc::Sender<ControlCommand>> {
        self.commands(&call_key(channel, user)?, &user.id).await
    }

    /// Detaches the connection of `user` from `channel`, leaving every other
    /// subject's connection on that channel attached.
    pub(super) async fn detach(&self, channel: &str, user: &User) {
        let Some(key) = call_key(channel, user) else {
            return;
        };
        if let Some(delivery) = self.delivery(&key, &user.id).await {
            self.remove(&key, &user.id, &delivery).await;
        }
    }

    /// Whether `delivery` is still the attachment of `key`.
    pub(super) async fn is_current(&self, key: &CallKey, delivery: &Arc<Mutex<()>>) -> bool {
        self.attached
            .lock()
            .await
            .get(key)
            .is_some_and(|attached| Arc::ptr_eq(&attached.delivery, delivery))
    }

    /// Detaches the connection `user` attached to `key` with `delivery`,
    /// after any delivery in flight finishes.
    pub(super) async fn remove(&self, key: &CallKey, user: &str, delivery: &Arc<Mutex<()>>) {
        let _delivery = delivery.lock().await;
        let mut calls = self.attached.lock().await;
        if calls.get(key).is_some_and(|attached| {
            attached.user == user && Arc::ptr_eq(&attached.delivery, delivery)
        }) {
            calls.remove(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(subject: &str) -> CallKey {
        CallKey {
            subject: subject.into(),
            channel: "/conversation/shared".into(),
        }
    }

    fn attached(user: &str) -> Attached {
        Attached {
            user: user.into(),
            commands: mpsc::channel(1).0,
            delivery: Arc::default(),
        }
    }

    #[tokio::test]
    async fn another_subject_can_neither_take_nor_block_a_channel_name() {
        let calls = Calls::default();
        calls.attach(key("mallory"), attached("m1")).await.unwrap();
        calls.attach(key("alice"), attached("a1")).await.unwrap();
        assert!(calls.commands(&key("alice"), "a1").await.is_some());
        assert!(calls.commands(&key("alice"), "m1").await.is_none());
        assert!(calls.commands(&key("bob"), "a1").await.is_none());
    }

    #[tokio::test]
    async fn a_subject_has_one_connection_per_channel() {
        let calls = Calls::default();
        calls.attach(key("alice"), attached("a1")).await.unwrap();
        assert!(calls.attach(key("alice"), attached("a2")).await.is_err());
        assert!(calls.contains(&key("alice")).await);
    }

    #[tokio::test]
    async fn only_the_attached_connection_can_detach() {
        let calls = Calls::default();
        let first = attached("a1");
        let delivery = first.delivery.clone();
        calls.attach(key("alice"), first).await.unwrap();
        calls.remove(&key("alice"), "a2", &delivery).await;
        assert!(calls.contains(&key("alice")).await);
        calls.remove(&key("alice"), "a1", &delivery).await;
        assert!(!calls.contains(&key("alice")).await);
    }

    fn user(id: &str, subject: Option<&str>) -> User {
        let mut user = User {
            id: id.into(),
            assigns: Default::default(),
            presence: None,
        };
        if let Some(subject) = subject {
            user.assigns.insert(SUBJECT_ASSIGN.into(), subject.into());
        }
        user
    }

    #[tokio::test]
    async fn two_subjects_on_one_channel_name_neither_take_nor_detach_the_other() {
        let channel = "/conversation/shared";
        let calls = Calls::default();
        let mallory = user("m1", Some("mallory"));
        let alice = user("a1", Some("alice"));
        calls.attach(key("mallory"), attached("m1")).await.unwrap();
        calls.attach(key("alice"), attached("a1")).await.unwrap();
        assert!(calls.commands_of(channel, &alice).await.is_some());
        assert!(calls
            .commands_of(channel, &user("m1", Some("alice")))
            .await
            .is_none());
        calls.detach(channel, &mallory).await;
        assert!(!calls.contains(&key("mallory")).await);
        assert!(calls.commands_of(channel, &alice).await.is_some());
        calls.detach(channel, &user("m1", Some("alice"))).await;
        calls.detach(channel, &user("a1", None)).await;
        assert!(calls.contains(&key("alice")).await);
    }
}
