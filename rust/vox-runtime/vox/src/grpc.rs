//! The gRPC transport: Vox's conversation, health, model, synthesis,
//! realtime, transcription and RTC services over one tonic server, with
//! reflection, behind the layer that admits each call by its scope.

mod access;
mod audio;
mod closing;
mod conversation;
mod models;
mod output;
mod realtime;
mod reflection;
mod serve;
mod status;
mod struct_json;

/// The protobuf messages and services generated from `vox.proto`.
pub mod wire {
    tonic::include_proto!("vox");
}

pub(crate) use access::owner_of;
pub(crate) use output::json_struct;
#[cfg(test)]
pub(crate) use reflection::DESCRIPTORS;
pub use serve::{serve, serve_listener, serve_with_rtc, serve_with_rtc_upload_limit};
pub(crate) use status::model_selection_status;
pub(crate) use struct_json::{struct_json, struct_json_map};
