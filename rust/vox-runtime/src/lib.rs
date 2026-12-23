//! Runtime pieces shared by the Vox speech engines: the GPU lane they share,
//! their CUDA worker processes, and PCM sample conversion.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cuda;
mod gpu;
pub mod pcm;

pub use gpu::{Class, Engine, Gpu, GpuError, Outcome, QueueLoad};
