//! Compressing PCM speech with an `ffmpeg` encoder process.

use std::{io, process::Stdio};

use axum::body::Bytes;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{ChildStdin, Command},
};
use tokio_stream::{Stream, StreamExt};

use super::Format;
use crate::{http::ApiError, speech::Error};

const PACKET_BYTES: usize = 8192;
const MP3_ARGUMENTS: &[&str] = &[
    "-c:a",
    "libmp3lame",
    "-b:a",
    "128k",
    "-write_xing",
    "0",
    "-id3v2_version",
    "0",
    "-f",
    "mp3",
];

/// The `ffmpeg` output arguments for `format`; `None` for the PCM formats
/// that need no encoder.
pub(super) fn arguments(format: Format) -> Option<&'static [&'static str]> {
    match format {
        Format::Wav | Format::Pcm => None,
        Format::Mp3 => Some(MP3_ARGUMENTS),
        Format::Flac => Some(&["-c:a", "flac", "-f", "flac"]),
        Format::Opus => Some(&["-c:a", "libopus", "-f", "ogg"]),
    }
}

/// `pcm` encoded as MP3 packets as they are produced.
pub(in crate::http) fn encode_mp3(
    pcm: impl Stream<Item = io::Result<Bytes>> + Send,
) -> Result<impl Stream<Item = io::Result<Bytes>> + Send, ApiError> {
    encoded_packets(pcm, MP3_ARGUMENTS)
}

/// Feeds 24 kHz mono PCM to `ffmpeg` with `output_args` and streams what it
/// writes. The stream fails when feeding or the encoder fails; spawning
/// fails with an internal error.
pub(super) fn encoded_packets(
    pcm: impl Stream<Item = io::Result<Bytes>> + Send,
    output_args: &[&str],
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
        ])
        .args(output_args)
        .arg("pipe:1")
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
            Err(io::Error::other("Speech encoding failed"))?;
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
