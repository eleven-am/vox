//! The system routes' answers: liveness and readiness probes, resident
//! models, memory, and freeing idle memory.

mod idle;
mod memory;
mod probes;
mod resident;

pub(crate) use idle::{TrimmedModels, UnloadedModels};
pub(crate) use memory::MemoryStatus;
pub(crate) use probes::{health, Health, Readiness};
pub(crate) use resident::LoadedModels;
