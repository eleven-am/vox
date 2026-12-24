//! FFmpeg as a sandboxed decoder from any whitelisted container to 16 kHz
//! mono `f32` PCM.

use std::{
    fs::File,
    io::{self, Seek},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, ChildStdout, Command},
    sync::OwnedSemaphorePermit,
    time::timeout,
};

use super::{RecordingFormat, RECORDING_FORMATS};
use crate::{
    wav_header::{complete_wav_file_sizes, complete_wav_sizes},
    Error, Result, SAMPLE_RATE,
};

const READ_BYTES: usize = 16 * 1024;
const DECODER_IDLE_LIMIT: Duration = Duration::from_secs(30);
const DECODER_ADDRESS_LIMIT: &str = "--as=1073741824";

/// A running FFmpeg process and the CPU slot it holds until it exits.
pub(super) struct RecordingDecoder {
    pcm: ChildStdout,
    process: Option<Child>,
    slot: Option<Arc<OwnedSemaphorePermit>>,
    bytes: Box<[u8; READ_BYTES]>,
}

impl RecordingDecoder {
    /// Starts decoding `file`, completing a placeholder WAV header in place,
    /// so the file must be open for writing. Fails with [`Error::InvalidAudio`]
    /// for an empty, non-regular or oversized file.
    pub(super) fn start(
        mut file: File,
        byte_limit: u64,
        slot: Arc<OwnedSemaphorePermit>,
        format: Option<RecordingFormat>,
    ) -> Result<Self> {
        let metadata = file.metadata().map_err(Error::Resource)?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > byte_limit {
            return Err(Error::InvalidAudio(
                "expected a nonempty regular file within the configured byte limit",
            ));
        }
        complete_wav_file_sizes(&file).map_err(Error::Resource)?;
        file.rewind().map_err(Error::Resource)?;
        Self::spawn(Stdio::from(file), "fd:", slot, format)
    }

    fn spawn(
        stdin: Stdio,
        input: &'static str,
        slot: Arc<OwnedSemaphorePermit>,
        format: Option<RecordingFormat>,
    ) -> Result<Self> {
        let mut command = Command::new("prlimit");
        command.args([DECODER_ADDRESS_LIMIT, "--", "ffmpeg"]).args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-max_alloc",
            "67108864",
            "-max_streams",
            "16",
            "-protocol_whitelist",
            "fd,pipe",
            "-format_whitelist",
            RECORDING_FORMATS,
            "-threads",
            "1",
        ]);
        if let Some(format) = format {
            command.args(["-f", format.0]);
        }
        let mut process = command
            .args([
                "-i",
                input,
                "-map",
                "0:a:0",
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                "1",
                "-ar",
                &SAMPLE_RATE.to_string(),
                "-c:a",
                "pcm_f32le",
                "-f",
                "f32le",
                "pipe:1",
            ])
            .stdin(stdin)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(Error::RecordingDecode)?;
        let pcm = process.stdout.take().unwrap();
        Ok(Self {
            pcm,
            process: Some(process),
            slot: Some(slot),
            bytes: Box::new([0; READ_BYTES]),
        })
    }

    pub(super) async fn fill(&mut self, audio: &mut Vec<f32>, target: usize) -> Result<bool> {
        let mut remainder = 0;
        while audio.len() < target {
            let limit = self.bytes.len().min((target - audio.len()) * 4);
            let n = timeout(
                DECODER_IDLE_LIMIT,
                self.pcm.read(&mut self.bytes[remainder..limit]),
            )
            .await
            .map_err(decoder_timeout)?
            .map_err(Error::RecordingDecode)?;
            if n == 0 {
                let status = timeout(DECODER_IDLE_LIMIT, self.process.as_mut().unwrap().wait())
                    .await
                    .map_err(decoder_timeout)?
                    .map_err(Error::RecordingDecode)?;
                self.process = None;
                self.slot = None;
                if !status.success() {
                    return Err(Error::RecordingDecode(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("FFmpeg exited with {status}"),
                    )));
                }
                if remainder != 0 {
                    return Err(Error::RecordingDecode(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "truncated decoded PCM",
                    )));
                }
                return Ok(true);
            }
            let total = n + remainder;
            let full_bytes = total / 4 * 4;
            for bytes in self.bytes[..full_bytes].chunks_exact(4) {
                let sample = f32::from_le_bytes(bytes.try_into().unwrap());
                if !sample.is_finite() {
                    return Err(Error::InvalidAudio("non-finite sample in recording"));
                }
                audio.push(sample.clamp(-1.0, 1.0));
            }
            self.bytes.copy_within(full_bytes..total, 0);
            remainder = total - full_bytes;
        }
        Ok(false)
    }
}

/// Decodes one encoded audio message of at most `sample_limit` samples; a WAV
/// header declaring an unknown or overlong length is completed first.
///
/// Fails with [`Error::InvalidAudio`] when the message decodes to more, and
/// with [`Error::RecordingDecode`] when FFmpeg rejects it.
pub async fn decode_audio_chunk(
    data: &[u8],
    slot: Arc<OwnedSemaphorePermit>,
    format: Option<RecordingFormat>,
    sample_limit: usize,
) -> Result<Vec<f32>> {
    let data = complete_wav_sizes(data);
    let data = data.as_ref();
    let mut decoder = RecordingDecoder::spawn(Stdio::piped(), "pipe:0", slot, format)?;
    let mut stdin = decoder.process.as_mut().unwrap().stdin.take().unwrap();
    let feed = async move {
        let result = timeout(DECODER_IDLE_LIMIT, stdin.write_all(data))
            .await
            .map_err(decoder_timeout)?
            .map_err(Error::RecordingDecode);
        drop(stdin);
        result
    };
    let mut samples = Vec::new();
    let read = async {
        if !decoder.fill(&mut samples, sample_limit + 1).await? {
            return Err(Error::InvalidAudio(
                "encoded audio frame exceeds its duration limit",
            ));
        }
        Ok(())
    };
    tokio::try_join!(feed, read)?;
    Ok(samples)
}

/// Scales decoded audio so its peak is at full scale; silence is left unchanged.
pub(crate) fn normalize_encoded(samples: &mut [f32]) {
    let peak = samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    if peak > 0.0 {
        samples.iter_mut().for_each(|sample| *sample /= peak);
    }
}

impl Drop for RecordingDecoder {
    fn drop(&mut self) {
        if let Some(mut process) = self.process.take() {
            let _ = process.start_kill();
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                let permit = self.slot.take();
                runtime.spawn(async move {
                    let _permit = permit;
                    let _ = process.wait().await;
                });
            }
        }
    }
}

fn decoder_timeout(error: tokio::time::error::Elapsed) -> Error {
    Error::RecordingDecode(io::Error::new(io::ErrorKind::TimedOut, error))
}
