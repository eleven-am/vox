//! Speech context: emotion, vocal and sound labels for a turn or recording,
//! produced in-process by the native SenseVoice and CED models.

mod analyzer;
mod audio;
mod cancellation;
mod context;
mod model_error;
#[cfg(test)]
mod model_fixtures;
mod models;
mod observations;
mod reduce;
mod sample_time;
mod sounds;
mod speaker;

pub(crate) use self::{
    analyzer::{Analyzer, Pending},
    context::Context,
};
