//! The response body for encoded speech: streamed as produced for
//! incremental formats, otherwise spooled to a file and sent complete.

use std::{io, time::Duration};

use axum::body::{Body, Bytes};
use tokio::{
    io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt},
    sync::OwnedSemaphorePermit,
    time::timeout,
};
use tokio_stream::{Stream, StreamExt};

use super::Format;
use crate::{
    http::ApiError,
    speech::{pcm::SAMPLE_RATE, Error},
};

const MAX_FILE_BYTES: u32 = 256 * 1024 * 1024;
const PACKET_BYTES: usize = 8192;
const PACKET_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// The body sending `packets` in `format`, holding `permit` until the body
/// is dropped.
///
/// Incremental formats stream after the first packet, a WAV behind an
/// unknown-length header, and fail if a packet takes over 30 seconds. Other
/// formats are spooled to a temporary file first and fail beyond 256 MiB.
pub(super) async fn reply(
    packets: impl Stream<Item = io::Result<Bytes>> + Send + 'static,
    format: Format,
    permit: OwnedSemaphorePermit,
) -> Result<Body, ApiError> {
    let mut packets = Box::pin(packets);
    let first = first_packet(&mut packets).await?;
    if format.incremental() {
        let body = async_stream::try_stream! {
            let _permit = permit;
            if format == Format::Wav {
                yield Bytes::copy_from_slice(&streaming_wav_header());
            }
            yield first;
            while let Some(packet) = timeout(PACKET_IDLE_TIMEOUT, packets.next())
                .await
                .map_err(|error| io::Error::new(io::ErrorKind::TimedOut, error))?
            {
                yield packet?;
            }
        };
        return Ok(Body::from_stream(
            body.map(|packet: io::Result<Bytes>| packet),
        ));
    }
    let file = tempfile::tempfile().map_err(|_| Error::Internal)?;
    let mut file = tokio::fs::File::from_std(file);
    let mut size = append_packet(&mut file, 0, first).await?;
    while let Some(packet) = packets.next().await {
        size = append_packet(&mut file, size, packet.map_err(|_| Error::Unavailable)?).await?;
    }
    file.flush().await.map_err(|_| Error::Internal)?;
    file.rewind().await.map_err(|_| Error::Internal)?;
    let body = async_stream::try_stream! {
        let _permit = permit;
        let mut buffer = vec![0u8; PACKET_BYTES];
        loop {
            let read = file.read(&mut buffer).await?;
            if read == 0 {
                break;
            }
            yield Bytes::copy_from_slice(&buffer[..read]);
        }
    };
    Ok(Body::from_stream(
        body.map(|packet: io::Result<Bytes>| packet),
    ))
}

async fn first_packet(
    packets: &mut (impl Stream<Item = io::Result<Bytes>> + Unpin),
) -> Result<Bytes, ApiError> {
    packets
        .next()
        .await
        .ok_or(Error::Internal)?
        .map_err(|_| Error::Unavailable.into())
}

async fn append_packet(
    file: &mut tokio::fs::File,
    size: u32,
    packet: Bytes,
) -> Result<u32, ApiError> {
    let size = size.saturating_add(u32::try_from(packet.len()).unwrap_or(u32::MAX));
    if size > MAX_FILE_BYTES {
        return Err(ApiError::invalid(
            "Audio exceeds the complete-file limit; use streamed MP3 or PCM",
        ));
    }
    file.write_all(&packet).await.map_err(|_| Error::Internal)?;
    Ok(size)
}

fn streaming_wav_header() -> [u8; 44] {
    let mut header =
        *b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\0\0\0\0\0\0\0\0\x02\0\x10\0data\0\0\0\0";
    header[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    header[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    header[28..32].copy_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    header[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
    header
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::body::to_bytes;
    use tokio::sync::Semaphore;

    use super::*;

    #[tokio::test]
    async fn incremental_wav_uses_python_unknown_length_header_before_pcm() {
        let permit = Arc::new(Semaphore::new(1)).acquire_owned().await.unwrap();
        let pcm = Bytes::from_static(&[1, 0, 2, 0]);
        let body = reply(tokio_stream::once(Ok(pcm.clone())), Format::Wav, permit)
            .await
            .unwrap();
        let bytes = to_bytes(body, 1024).await.unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[4..8], &u32::MAX.to_le_bytes());
        assert_eq!(&bytes[40..44], &u32::MAX.to_le_bytes());
        assert_eq!(&bytes[44..], pcm.as_ref());
    }

    #[tokio::test]
    async fn complete_encoded_response_holds_admission_until_body_drop() {
        let pool = Arc::new(Semaphore::new(1));
        let permit = pool.clone().acquire_owned().await.unwrap();
        let flac = Bytes::from_static(b"fLaC");
        let body = reply(tokio_stream::once(Ok(flac.clone())), Format::Flac, permit)
            .await
            .unwrap();
        assert!(pool.clone().try_acquire_owned().is_err());
        let output = to_bytes(body, 1024).await.unwrap();
        assert_eq!(output, flac);
        assert!(pool.try_acquire_owned().is_ok());
    }

    #[tokio::test]
    async fn interrupted_stream_is_an_error_not_a_complete_file() {
        let pool = Arc::new(Semaphore::new(1));
        let permit = pool.clone().acquire_owned().await.unwrap();
        let packets = tokio_stream::iter([
            Ok(Bytes::from_static(&[0, 0])),
            Err(io::Error::other("synthesis stopped")),
        ]);
        let body = reply(packets, Format::Pcm, permit).await.unwrap();
        assert!(to_bytes(body, 1024).await.is_err());
        assert!(pool.try_acquire_owned().is_ok());
    }
}
