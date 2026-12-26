//! The PondSocket JSON vocabulary of RTC and conversation control: decoding
//! client commands and encoding control events.

#[cfg(test)]
mod command_tests;
mod commands;
mod conversation_events;
#[cfg(test)]
mod event_tests;
mod events;
mod reply;
mod session_update;

use serde::Deserialize;
use serde_json::Value;

pub(in crate::rtc) use self::events::{CONTROL_READY, SESSION_CLOSED};
pub(super) use self::{
    commands::browser_command,
    events::{native_event, outgoing},
};
use crate::conversation::Error;

/// An application event relayed between the agent and the browser's data
/// channel.
#[derive(Clone, Deserialize, serde::Serialize)]
pub(super) struct ApplicationEvent {
    /// The event name.
    pub(super) event: String,
    /// The event payload, `null` when absent.
    #[serde(default)]
    pub(super) payload: Value,
}

impl ApplicationEvent {
    /// Whether the event name is non-empty, at most 128 bytes, and free of
    /// control characters.
    pub(super) fn valid(&self) -> bool {
        !self.event.trim().is_empty()
            && self.event.len() <= 128
            && !self.event.chars().any(char::is_control)
    }
}

fn parse<T: serde::de::DeserializeOwned>(payload: Value) -> Result<T, Error> {
    serde_json::from_value(payload).map_err(|_| invalid("Invalid conversation payload"))
}

fn invalid(message: &'static str) -> Error {
    Error::Invalid(message.into())
}
