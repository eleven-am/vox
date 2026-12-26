//! The socket and data-channel envelopes used in RTC acceptance.

use serde_json::{json, Value};
use tokio_tungstenite::tungstenite::Message;

pub(super) fn socket_frame(id: &str, action: &str, event: &str, payload: Value) -> Message {
    Message::Text(
        json!({
            "action": action, "event": event, "payload": payload,
            "requestId": event, "channelName": format!("/rtc/{id}"),
        })
        .to_string()
        .into(),
    )
}

pub(super) fn control_frame(event: &str, payload: Value) -> String {
    json!({"control": true, "event": event, "payload": payload}).to_string()
}
