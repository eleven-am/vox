//! Saved voices: the private store of cloned Chatterbox references, the
//! records it lists, and the import of a Python Vox voices directory.

mod ids;
mod legacy;
mod preparation;
mod reference;
mod store;

pub(crate) use ids::valid_id;
pub use legacy::import_python_voices;
pub(crate) use store::Store;

/// Largest voice upload accepted, in bytes.
pub(crate) const MAX_SOURCE_BYTES: usize = 8 * 1024 * 1024;

/// The largest voice upload accepted when uploads are limited to
/// `upload_bytes`: the smaller of that and [`MAX_SOURCE_BYTES`].
pub(crate) fn source_limit(upload_bytes: usize) -> usize {
    MAX_SOURCE_BYTES.min(upload_bytes)
}

/// Largest value of one text field of a voice, in bytes.
pub(crate) const MAX_METADATA_BYTES: usize = 1024;

/// Why a voice operation failed.
#[derive(Debug)]
pub(crate) enum Error {
    /// The request is invalid, for the given reason.
    Invalid(&'static str),
    /// The requested model does not serve saved voices.
    ModelSelection(crate::models::SelectionError),
    /// No saved voice has the given ID.
    Missing,
    /// The store holds its maximum number or size of voices.
    Full,
    /// Every store or decoder slot is in use.
    Busy,
    /// The store could not be read or written.
    Unavailable,
}

impl From<rusqlite::Error> for Error {
    fn from(_: rusqlite::Error) -> Self {
        Self::Unavailable
    }
}

/// A voice as listed to clients.
pub(crate) struct Metadata {
    /// The voice ID.
    pub(crate) id: String,
    /// The display name.
    pub(crate) name: String,
    /// The model that speaks with this voice.
    pub(crate) model: &'static str,
    /// The voice's language, if known.
    pub(crate) language: Option<String>,
    /// The voice's gender, if given.
    pub(crate) gender: Option<String>,
    /// A short description, if any.
    pub(crate) description: Option<String>,
    /// Whether the voice was cloned from a reference recording.
    pub(crate) is_cloned: bool,
}

impl Metadata {
    /// A built-in voice of `model`, in `language`.
    pub(crate) fn available(
        id: &str,
        name: &str,
        model: &'static str,
        language: &'static str,
        gender: Option<&'static str>,
        is_cloned: bool,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            model,
            language: Some(language.into()),
            gender: gender.map(Into::into),
            description: None,
            is_cloned,
        }
    }

    /// A saved Chatterbox voice as the store holds it.
    fn stored(
        id: String,
        name: String,
        language: Option<String>,
        gender: Option<String>,
        description: Option<String>,
    ) -> Self {
        Self {
            id,
            name,
            model: vox_tts::CHATTERBOX_MODEL,
            language,
            gender,
            description,
            is_cloned: true,
        }
    }
}

/// A newly saved voice and when it was saved.
pub(crate) struct Registration {
    /// The saved voice.
    pub(crate) voice: Metadata,
    /// Seconds since the Unix epoch at which it was saved.
    pub(crate) created_at: i64,
}

/// A voice to save: its name, reference recording and optional details.
pub(crate) struct NewVoice {
    /// The display name, trimmed before it is stored.
    pub(crate) name: String,
    /// The reference recording, WAV or any format the decoder reads.
    pub(crate) audio: Vec<u8>,
    /// The voice's language.
    pub(crate) language: Option<String>,
    /// The voice's gender.
    pub(crate) gender: Option<String>,
    /// What the reference recording says.
    pub(crate) reference_text: Option<String>,
}
