//! Bound encoder lifetime even when HTTP/2 stops polling the response.

use tokio::{
    sync::mpsc,
    time::{timeout_at, Instant},
};
use tokio_stream::{Stream, StreamExt};
use tonic::Status;

use super::{finalize, wire::AudioChunk, AudioStream};
use crate::grpc::status::speech_status;
use crate::speech::{encoder::PACKET_IDLE_TIMEOUT, Error};

/// MP3 frames and Ogg pages can stream because gRPC can signal late errors
/// in trailers. HTTP keeps its complete-file contract for Opus. A separate
/// producer enforces the idle limit even when the response is never polled.
pub(super) fn encoded_stream(
    chunks: impl Stream<Item = Result<AudioChunk, Status>> + Send + 'static,
) -> AudioStream {
    let (sender, mut receiver) = mpsc::channel(1);
    let producer = tokio::spawn(pump(finalize(chunks), sender));
    Box::pin(async_stream::try_stream! {
        while let Some(chunk) = receiver.recv().await {
            yield chunk;
        }
        producer.await.map_err(|_| speech_status(Error::Internal))??;
    })
}

async fn pump(mut chunks: AudioStream, sender: mpsc::Sender<AudioChunk>) -> Result<(), Status> {
    loop {
        let deadline = Instant::now() + PACKET_IDLE_TIMEOUT;
        let next = tokio::select! {
            _ = sender.closed() => return Ok(()),
            result = timeout_at(deadline, chunks.next()) => result.map_err(idle)?,
        };
        let Some(chunk) = next else {
            return Ok(());
        };
        if timeout_at(deadline, sender.send(chunk?))
            .await
            .map_err(idle)?
            .is_err()
        {
            return Ok(());
        }
    }
}

fn idle(_: tokio::time::error::Elapsed) -> Status {
    Status::deadline_exceeded("Speech stream idle")
}
