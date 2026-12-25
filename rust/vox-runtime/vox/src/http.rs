//! The HTTP API: OpenAI-compatible speech and transcription endpoints,
//! streaming sockets, model and voice management, and health probes.

mod access;
#[cfg(test)]
pub(crate) mod declared_routes;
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
mod served;
mod stream_end;
mod synthesis;
mod transcription;
mod voices;

pub(crate) use access::guard;
use error::ApiError;
pub use policy::{check_cors_origins, with_request_policy};
use router::App;
pub use router::{parse_upload_limit, router};
pub use served::served_app;

/// Upload limit used when `VOX_MAX_UPLOAD_BYTES` is not set: 512 MiB.
pub const DEFAULT_UPLOAD_BYTES: usize = 512 * 1024 * 1024;
