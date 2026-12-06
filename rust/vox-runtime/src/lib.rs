#![forbid(unsafe_code)]

pub mod cuda;
mod gpu;

pub use gpu::{Class, Engine, Gpu, GpuError, Outcome, QueueLoad};
