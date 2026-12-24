//! Speech context: emotion, vocal and sound labels for a turn or recording,
//! produced by a CPU Python worker behind a line-delimited JSON bridge.

mod analyzer;
mod audio;
mod bridge;
mod context;
mod observations;
mod reduce;

pub(crate) use self::{
    analyzer::{Analyzer, Pending},
    bridge::Bridge,
    context::Context,
};
