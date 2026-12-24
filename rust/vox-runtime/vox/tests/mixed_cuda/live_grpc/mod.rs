//! Live gRPC acceptance measurements, grouped by the behaviour each module checks.

pub(crate) mod acceptance;
pub(crate) mod audio_clock;
pub(crate) mod baseline;
pub(crate) mod call;
pub(crate) mod continuation_checks;
pub(crate) mod control_speech;
pub(crate) mod interruption_controls;
pub(crate) mod isolated_evidence;
pub(crate) mod multilingual_turns;
pub(crate) mod outcome;
pub(crate) mod overlap;
pub(crate) mod preview_agent;
pub(crate) mod synthesis_smoke;
pub(crate) mod trials;
pub(crate) mod turn_events;

pub(crate) const ASSISTANT_TEXT: &str =
    "The assistant is preparing an unrelated report about railway timetables and coastal weather. ";
