//! A safe API over the sherpa-onnx C interface for the SenseVoice recognizer.
//!
//! This is the only crate in the Vox workspace that may contain `unsafe`
//! code: the C API is the only way to read SenseVoice's emotion and
//! audio-event tags, so the FFI is confined to the `recognizer` module and
//! every other crate keeps `#![forbid(unsafe_code)]`.

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod error;
#[allow(unsafe_code)]
mod recognizer;

pub use error::Error;
pub use recognizer::{Recognizer, SAMPLE_RATE};
