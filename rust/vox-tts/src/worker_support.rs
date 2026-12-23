//! Checks shared by the engine adapters and their workers.

use std::io;

use crate::Error;

/// Whether `samples` is nonempty, within `max_samples`, finite and audible.
pub(crate) fn valid_pcm(samples: &[f32], max_samples: usize) -> bool {
    !samples.is_empty()
        && samples.len() <= max_samples
        && samples.iter().all(|sample| sample.is_finite())
        && samples.iter().any(|sample| sample.abs() > 0.0001)
}

/// Reports an I/O failure as an engine failure.
pub(crate) fn model_error(error: io::Error) -> Error {
    Error::Model(error.to_string())
}
