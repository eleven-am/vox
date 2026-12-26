//! Encoding control events as PondSocket event names and JSON payloads.

use serde_json::{json, Value};

use super::{
    conversation_events::{conversation_event, session_created},
    ApplicationEvent,
};
use crate::{grpc::wire::converse_server_message::Msg as Event, rtc::ControlEvent};

pub(in crate::rtc) const CONTROL_READY: &str = "rtc.control.ready";
pub(in crate::rtc) const SESSION_CLOSED: &str = "rtc.session.closed";

/// The PondSocket event name and payload of `event` in session `id`.
pub(in crate::rtc) fn outgoing(event: ControlEvent, id: &str) -> (&'static str, Value) {
    let (name, mut payload) = match event {
        ControlEvent::SocketReady(generation) => (CONTROL_READY, json!({"generation":generation})),
        ControlEvent::Attached => ("rtc.session.attached", json!({"provider":"pondsocket"})),
        ControlEvent::Answer { answer, generation } => (
            "rtc.answer",
            json!({"answer":{"type":answer.r#type,"sdp":answer.sdp},"generation":generation}),
        ),
        ControlEvent::Candidate {
            candidate,
            generation,
        } => (
            "rtc.ice_candidate",
            json!({"candidate":candidate,"generation":generation}),
        ),
        ControlEvent::PeerState {
            event,
            state,
            generation,
        } => (event, json!({"state":state,"generation":generation})),
        ControlEvent::Error {
            code,
            message,
            recoverable,
            generation,
        } => (
            "rtc.signaling_error",
            json!({"code":code,"message":message,"recoverable":recoverable,"generation":generation}),
        ),
        ControlEvent::Disconnected(reason) => ("rtc.client.disconnected", json!({"reason":reason})),
        ControlEvent::Closed(reason) => (SESSION_CLOSED, json!({"reason":reason})),
        ControlEvent::FromBrowser(event) => (
            "browser.event",
            json!({"event":event.event,"payload":event.payload}),
        ),
        ControlEvent::Conversation(event) => conversation_event(event),
        ControlEvent::SessionConfigured {
            session,
            speech_context,
            word_timestamps,
        } => (
            "session.created",
            session_created(session, speech_context, word_timestamps),
        ),
    };
    scope_payload(&mut payload, id);
    (name, payload)
}

fn scope_payload(payload: &mut Value, id: &str) {
    if let Some(fields) = payload.as_object_mut() {
        fields.insert("session_id".into(), json!(id));
        fields.retain(|key, value| !value.is_null() || key == "candidate" || key == "payload");
    }
}

/// The browser-facing copy of a conversation event for the data channel, or
/// `None` for events only the agent receives.
pub(in crate::rtc) fn native_event(event: &Event, id: &str) -> Option<ApplicationEvent> {
    if !matches!(
        event,
        Event::SpeechStarted(_)
            | Event::SpeechStopped(_)
            | Event::TranscriptDelta(_)
            | Event::TranscriptDone(_)
            | Event::StateChanged(_)
            | Event::InterruptionDetected(_)
            | Event::InterruptionFalsePositive(_)
            | Event::ResponseCreated(_)
            | Event::ResponseDone(_)
            | Event::ResponseCancelled(_)
            | Event::ResponseSpokenText(_)
            | Event::AudioSuspend(_)
            | Event::AudioResume(_)
            | Event::AudioClear(_)
    ) {
        return None;
    }
    let (event, payload) = outgoing(ControlEvent::Conversation(event.clone()), id);
    Some(ApplicationEvent {
        event: event.into(),
        payload,
    })
}
