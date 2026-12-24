//! The HTTP API: OpenAI-compatible speech and transcription endpoints,
//! streaming sockets, model and voice management, and health probes.

mod authentication;
mod error;
mod models;
mod narration;
mod openapi;
mod output;
mod policy;
mod probes;
mod realtime;
mod recording_stream;
mod request_id;
mod router;
mod synthesis;
mod transcription;
mod voices;

use authentication::{authenticate, check_key};
use error::ApiError;
pub use policy::with_request_policy;
pub use router::router;
use router::App;

/// Upload limit used when `VOX_MAX_UPLOAD_BYTES` is not set: 512 MiB.
pub const DEFAULT_UPLOAD_BYTES: usize = 512 * 1024 * 1024;
