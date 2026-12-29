//! Compressing PCM speech with an `ffmpeg` encoder process.

use std::{io, process::Stdio};

use bytes::Bytes;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{ChildStdin, Command},
};
use tokio_stream::{Stream, StreamExt};

use super::{pcm::SAMPLE_RATE, Error};

/// Maximum bytes read at once from an encoder or spooled audio file.
pub(crate) const PACKET_BYTES: usize = 8192;
/// Longest wait for a speech packet to make progress.
pub(crate) const PACKET_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
/// The clock rate signaled by an Ogg Opus decoder.
pub(crate) const OGG_OPUS_RATE: u32 = 48_000;
const MP3_BITRATE: &str = "128k";
const MP3_ARGUMENTS: &[&str] = &[
    "-c:a",
    "libmp3lame",
    "-b:a",
    MP3_BITRATE,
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
            Self::OggOpus => OGG_OPUS_RATE,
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

    /// Stream one file from mono PCM16 at `SAMPLE_RATE`, with failures as `E`.
    /// Input and encoder errors terminate the stream without a successful end.
    pub(crate) fn encode<E: From<io::Error> + Send>(
        self,
        pcm: impl Stream<Item = Result<Bytes, E>> + Send,
    ) -> Result<impl Stream<Item = Result<Bytes, E>> + Send, Error> {
        encode_with(self.arguments(), pcm)
    }
}

/// Accept explicit output arguments so tests can force a real FFmpeg failure.
fn encode_with<E: From<io::Error> + Send>(
    arguments: &[&str],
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
        .args(arguments)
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
        let mut written = None;
        let mut buffer = vec![0u8; PACKET_BYTES];
        loop {
            let count = tokio::select! {
                result = &mut feed, if written.is_none() => result.map(|outcome| {
                    written = Some(outcome);
                    None
                }),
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
        let written = match written {
            Some(result) => result,
            None => feed.await?,
        };
        check_exit(child.wait().await?, written)?;
    })
}

/// Prefer the encoder's exit status to the broken pipe caused by its exit.
fn check_exit(status: std::process::ExitStatus, written: io::Result<()>) -> io::Result<()> {
    if !status.success() {
        return Err(io::Error::other(format!(
            "Speech encoding failed: {status}"
        )));
    }
    written
}

/// Propagate synthesis failures immediately. Defer pipe errors until stdout is drained.
async fn feed_encoder<E>(
    pcm: impl Stream<Item = Result<Bytes, E>>,
    mut stdin: ChildStdin,
) -> Result<io::Result<()>, E> {
    tokio::pin!(pcm);
    while let Some(packet) = pcm.next().await {
        if let Err(error) = stdin.write_all(&packet?).await {
            return Ok(Err(error));
        }
    }
    Ok(stdin.shutdown().await)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn failed_encoder_reports_its_exit_even_when_the_input_pipe_breaks() {
        let pcm = tokio_stream::once(Ok::<_, io::Error>(Bytes::from(vec![0; 2 * 1024 * 1024])));
        let packets = encode_with(&["-f", "unknown-vox-format"], pcm).unwrap();
        tokio::pin!(packets);
        let error = packets.next().await.unwrap().unwrap_err();
        let message = error.to_string();
        assert!(message.starts_with("Speech encoding failed: "), "{message}");
        assert!(packets.next().await.is_none());
    }
}
