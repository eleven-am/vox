//! Why a speech-context model failed to load or to analyse audio.

use std::{
    fmt,
    path::{Path, PathBuf},
};

/// A failure of one of the native speech-context models.
#[derive(Debug)]
pub(crate) enum ModelError {
    /// A file the model needs is not in its directory.
    MissingFile(PathBuf),
    /// A model file or an engine result is not in the expected shape.
    Invalid(String),
    /// The inference engine refused to create or run the named model.
    Engine(&'static str),
    /// The arguments cannot be passed to the inference engine.
    Rejected(String),
    /// The analysis was stopped before it finished.
    Cancelled,
}

impl fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingFile(path) => write!(formatter, "missing model file {}", path.display()),
            Self::Invalid(reason) => write!(formatter, "invalid model data: {reason}"),
            Self::Engine(model) => write!(
                formatter,
                "the {model} model failed in the inference engine"
            ),
            Self::Rejected(reason) => {
                write!(
                    formatter,
                    "{reason}: cannot be passed to the inference engine"
                )
            }
            Self::Cancelled => formatter.write_str("the analysis was cancelled"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<vox_sensevoice::Error> for ModelError {
    fn from(error: vox_sensevoice::Error) -> Self {
        match error {
            vox_sensevoice::Error::InvalidInput(reason) => Self::Rejected(reason),
            vox_sensevoice::Error::Engine => Self::Engine("SenseVoice"),
        }
    }
}

/// Returns `directory/name`, or [`ModelError::MissingFile`] when it is not a file.
pub(super) fn require_file(directory: &Path, name: &str) -> Result<PathBuf, ModelError> {
    let path = directory.join(name);
    if path.is_file() {
        Ok(path)
    } else {
        Err(ModelError::MissingFile(path))
    }
}
