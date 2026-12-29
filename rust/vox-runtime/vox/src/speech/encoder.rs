//! Compressing PCM speech with an `ffmpeg` encoder process.

use std::{io, process::Stdio};

use bytes::Bytes;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{ChildStdin, Command},
};
use tokio_stream::{Stream, StreamExt};

use super::{pcm::SAMPLE_RATE, Error};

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

/// A compressed mono speech stream produced by FFmpeg.
#[derive(Clone, Copy)]
pub(crate) enum Codec {
    Mp3,
    Flac,
    OggOpus,
}

impl Codec {
    /// The decoder output rate. Ogg Opus uses a 48 kHz clock for 24 kHz input.
    pub(crate) fn sample_rate(self) -> u32 {
        match self {
            Self::OggOpus => 48_000,
            Self::Mp3 | Self::Flac => SAMPLE_RATE,
        }
    }

    fn arguments(self) -> &'static [&'static str] {
        match self {
            Self::Mp3 => MP3_ARGUMENTS,
            Self::Flac => &["-c:a", "flac", "-f", "flac"],
            Self::OggOpus => &["-c:a", "libopus", "-f", "ogg"],
        }
    }

    /// Stream one encoded file from mono PCM16. A spawn failure is immediate.
    /// Input and encoder errors terminate the stream without a successful end.
    pub(crate) fn encode<E: From<io::Error> + Send>(
        self,
        pcm: impl Stream<Item = Result<Bytes, E>> + Send,
    ) -> Result<impl Stream<Item = Result<Bytes, E>> + Send, Error> {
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
                &SAMPLE_RATE.to_string(),
                "-ac",
                "1",
                "-i",
                "pipe:0",
            ])
            .args(self.arguments())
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
                    read = stdout.read(&mut buffer) => read.map(Some).map_err(E::from),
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
}

async fn feed_encoder<E: From<io::Error>>(
    pcm: impl Stream<Item = Result<Bytes, E>>,
    mut stdin: ChildStdin,
) -> Result<(), E> {
    tokio::pin!(pcm);
    while let Some(packet) = pcm.next().await {
        stdin.write_all(&packet?).await?;
    }
    stdin.shutdown().await.map_err(E::from)
}
