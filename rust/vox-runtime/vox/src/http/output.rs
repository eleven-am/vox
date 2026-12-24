//! Encoding a synthesis as the audio body of a speech response.

mod body;
mod encoder;
mod format;
mod pcm;

use std::io;

use axum::body::Body;
use tokio::sync::OwnedSemaphorePermit;
use tokio_stream::StreamExt;
use vox_tts::Synthesis;

use super::ApiError;
use crate::speech::Error;
pub(super) use encoder::encode_mp3;
pub(super) use format::Format;
pub(super) use pcm::{pcm16_bytes, pcm16_samples};

/// Encodes `synthesis` as a `format` response body that holds `permit`
/// until it is dropped.
///
/// Waits for the first audio so a failed synthesis is an error response
/// rather than an empty body. Fails when the synthesis produces no valid
/// audio or the encoder cannot start.
pub(super) async fn encode(
    synthesis: Synthesis,
    format: Format,
    permit: OwnedSemaphorePermit,
) -> Result<Body, ApiError> {
    let mut pcm = Box::pin(pcm::packets(synthesis));
    let first = pcm.next().await.ok_or(Error::Internal)??;
    let pcm = pcm.map(|packet| packet.map_err(|error| io::Error::other(format!("{error:?}"))));
    let pcm = tokio_stream::once(Ok(first)).chain(pcm);
    if let Some(args) = encoder::arguments(format) {
        let packets = encoder::encoded_packets(pcm, args)?;
        return body::reply(packets, format, permit).await;
    }
    body::reply(pcm, format, permit).await
}
