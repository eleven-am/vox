//! The gRPC services for one-shot audio work: health and loaded models,
//! speech synthesis with saved voices, and recording transcription.

mod admission;
mod health;
mod synthesis;
mod transcription;

pub(super) use health::health_service;
pub(super) use synthesis::synthesis_service;
pub(super) use transcription::transcription_service;
