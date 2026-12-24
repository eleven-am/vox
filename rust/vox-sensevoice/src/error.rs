//! Why a SenseVoice recognizer could not be created or run.

use std::fmt;

/// A failure creating a [`Recognizer`](crate::Recognizer) or decoding with it.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// An argument cannot be passed to the engine, for example a path with a
    /// NUL byte or more samples than the engine can address.
    InvalidInput(String),
    /// The inference engine refused to create or run the model.
    Engine,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(reason) => write!(formatter, "invalid input: {reason}"),
            Self::Engine => {
                formatter.write_str("the SenseVoice model failed in the inference engine")
            }
        }
    }
}

impl std::error::Error for Error {}
