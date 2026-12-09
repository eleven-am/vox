use std::{io, process::Stdio, time::Duration};

use axum::body::{Body, Bytes};
use tokio::{
    io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt},
    process::{ChildStdin, Command},
    sync::OwnedSemaphorePermit,
    time::timeout,
};
use tokio_stream::{Stream, StreamExt};
use vox_tts::{Event, Synthesis};

use super::ApiError;
use crate::speech::Error;

const SAMPLE_RATE: u32 = 24_000;
const MAX_FILE_BYTES: u32 = 256 * 1024 * 1024;
const PACKET_BYTES: usize = 8192;
const PACKET_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Format {
    Mp3,
    Wav,
    Pcm,
}

impl Format {
    pub(super) fn parse(value: Option<&str>) -> Result<Self, ApiError> {
        match value {
            None | Some("mp3") => Ok(Self::Mp3),
            Some("wav") => Ok(Self::Wav),
            Some("pcm") => Ok(Self::Pcm),
            _ => Err(ApiError::invalid(
                "Supported speech formats are mp3, wav, and pcm",
            )),
        }
    }

    pub(super) fn content_type(self) -> &'static str {
        match self {
            Self::Mp3 => "audio/mpeg",
            Self::Wav => "audio/wav",
            Self::Pcm => "application/octet-stream",
        }
    }
}

pub(super) async fn encode(
    synthesis: Synthesis,
    format: Format,
    streaming: bool,
    permit: OwnedSemaphorePermit,
) -> Result<Body, ApiError> {
    let mut pcm = Box::pin(pcm_packets(synthesis));
    let first = pcm.next().await.ok_or(Error::Internal)??;
    let pcm = pcm.map(|packet| packet.map_err(|error| io::Error::other(format!("{error:?}"))));
    let pcm = tokio_stream::once(Ok(first)).chain(pcm);
    if format == Format::Mp3 {
        let packets = mp3_packets(pcm)?;
        return reply_body(packets, format, streaming, permit).await;
    }
    reply_body(pcm, format, streaming, permit).await
}

fn pcm_packets(mut synthesis: Synthesis) -> impl Stream<Item = Result<Bytes, Error>> + Send {
    async_stream::try_stream! {
        let mut sample_count = 0u64;
        loop {
            match synthesis.next_event().await.map_err(Error::from)? {
                Some(Event::Audio(audio)) if audio.sample_rate == SAMPLE_RATE => {
                    if audio.samples.is_empty() || audio.samples.iter().any(|sample| !sample.is_finite()) {
                        Err(Error::Internal)?;
                    }
                    sample_count += audio.samples.len() as u64;
                    let pcm = audio.samples.into_iter().flat_map(|sample| {
                        ((sample.clamp(-1.0, 32767.0 / 32768.0) * 32768.0).round() as i16)
                            .to_le_bytes()
                    }).collect::<Vec<_>>();
                    yield Bytes::from(pcm);
                }
                Some(Event::SpanStarted { .. } | Event::SpanSized { .. }) => (),
                Some(Event::Completed { samples }) if samples > 0 && samples == sample_count => break,
                _ => Err(Error::Internal)?,
            }
        }
    }
}

fn mp3_packets(
    pcm: impl Stream<Item = io::Result<Bytes>> + Send,
) -> Result<impl Stream<Item = io::Result<Bytes>> + Send, ApiError> {
    let mut encoder = Command::new("ffmpeg");
    let mut child = encoder
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "96k",
            "-write_xing",
            "0",
            "-f",
            "mp3",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| Error::Internal)?;
    let stdin = child.stdin.take().ok_or(Error::Internal)?;
    let mut stdout = child.stdout.take().ok_or(Error::Internal)?;
    Ok(async_stream::try_stream! {
        let feed = feed_encoder(pcm, stdin);
        tokio::pin!(feed);
        let mut fed = false;
        let mut buffer = vec![0u8; PACKET_BYTES];
        loop {
            let count = tokio::select! {
                result = &mut feed, if !fed => {
                    fed = true;
                    result.map(|()| None)
                }
                read = stdout.read(&mut buffer) => read.map(Some),
            }?;
            let Some(count) = count else {
                continue;
            };
            if count == 0 {
                break;
            }
            yield Bytes::copy_from_slice(&buffer[..count]);
        }
        if !fed {
            feed.await?;
        }
        if !child.wait().await?.success() {
            Err(io::Error::other("MP3 encoding failed"))?;
        }
    })
}

async fn feed_encoder(
    pcm: impl Stream<Item = io::Result<Bytes>>,
    mut stdin: ChildStdin,
) -> io::Result<()> {
    tokio::pin!(pcm);
    while let Some(packet) = pcm.next().await {
        stdin.write_all(&packet?).await?;
    }
    stdin.shutdown().await
}

async fn reply_body(
    packets: impl Stream<Item = io::Result<Bytes>> + Send + 'static,
    format: Format,
    streaming: bool,
    permit: OwnedSemaphorePermit,
) -> Result<Body, ApiError> {
    let mut packets = Box::pin(packets);
    let first = first_packet(&mut packets).await?;
    if streaming {
        let body = async_stream::try_stream! {
            let _permit = permit;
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
        if format == Format::Wav {
            yield Bytes::copy_from_slice(&wav_header(size));
        }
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

fn wav_header(data_len: u32) -> [u8; 44] {
    let mut header =
        *b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\0\0\0\0\0\0\0\0\x02\0\x10\0data\0\0\0\0";
    header[4..8].copy_from_slice(&(36 + data_len).to_le_bytes());
    header[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    header[28..32].copy_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    header[40..44].copy_from_slice(&data_len.to_le_bytes());
    header
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use std::sync::Arc;
    use tokio::sync::Semaphore;

    #[tokio::test]
    async fn wav_sizes_match_the_actual_payload_and_release_admission_after_body_drop() {
        let pool = Arc::new(Semaphore::new(1));
        let permit = pool.clone().acquire_owned().await.unwrap();
        let pcm = Bytes::from_static(&[0x01, 0x00, 0xff, 0x7f]);
        let body = reply_body(
            tokio_stream::once(Ok(pcm.clone())),
            Format::Wav,
            false,
            permit,
        )
        .await
        .unwrap();
        assert!(pool.clone().try_acquire_owned().is_err());
        let output = to_bytes(body, 1024).await.unwrap();
        assert_eq!(&output[0..4], b"RIFF");
        assert_eq!(&output[4..8], &40u32.to_le_bytes());
        assert_eq!(&output[24..28], &24_000u32.to_le_bytes());
        assert_eq!(&output[40..44], &4u32.to_le_bytes());
        assert_eq!(&output[44..], pcm.as_ref());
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
        let body = reply_body(packets, Format::Pcm, true, permit)
            .await
            .unwrap();
        assert!(to_bytes(body, 1024).await.is_err());
        assert!(pool.try_acquire_owned().is_ok());
    }
}
