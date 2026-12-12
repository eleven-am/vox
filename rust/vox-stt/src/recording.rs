use std::{
    fs::File,
    io::{self, Seek},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

use tokio::{
    io::AsyncReadExt,
    process::{Child, ChildStdout, Command},
    sync::OwnedSemaphorePermit,
    time::timeout,
};

use crate::{
    context_audio::{Capture, ContextAudio},
    scheduler::Admission,
    stitch::{Stitcher, Window, OVERLAP_SAMPLES},
    Error, Result, TranscriptSegment, MAX_WINDOW_SAMPLES, SAMPLE_RATE,
};

const WINDOW_STEP: usize = MAX_WINDOW_SAMPLES - OVERLAP_SAMPLES;
const MIN_DECODE_SAMPLES: usize = SAMPLE_RATE as usize / 4;
const READ_BYTES: usize = 16 * 1024;
const DECODER_IDLE_LIMIT: Duration = Duration::from_secs(30);
const DECODER_ADDRESS_LIMIT: &str = "--as=1073741824";

#[derive(Debug)]
pub struct RecordingSummary {
    pub duration_samples: u64,
    pub segments: u64,
    pub context_audio: Option<ContextAudio>,
}

pub(crate) async fn transcribe(
    mut admission: Admission,
    file: File,
    byte_limit: u64,
    capture_context: bool,
    mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
) -> Result<RecordingSummary> {
    let mut decoder = RecordingDecoder::start(file, byte_limit, admission.hold_slot())?;
    let mut stitcher = Stitcher::default();
    let mut summary = RecordingSummary {
        duration_samples: 0,
        segments: 0,
        context_audio: None,
    };
    let mut context = capture_context.then(Capture::default);
    let mut audio = Vec::with_capacity(MAX_WINDOW_SAMPLES);
    let mut offset = 0;
    loop {
        let eof = decoder.fill(&mut audio).await?;
        let already_covered = if offset == 0 { 0 } else { OVERLAP_SAMPLES };
        if audio.len() <= already_covered {
            break;
        }
        let end = offset + audio.len() as u64;
        summary.duration_samples = end;
        if let Some(context) = &mut context {
            context.append(offset, audio.iter().copied());
        }
        let mut window = Vec::with_capacity(MAX_WINDOW_SAMPLES);
        window.extend_from_slice(&audio);
        if window.len() < MIN_DECODE_SAMPLES {
            window.resize(MIN_DECODE_SAMPLES, 0.0);
        }
        let decoded = admission.decode(window).await?;
        let window = Window::from_recognition(decoded, offset, end);
        if let Some(segment) = stitcher.push(window)? {
            emit(segment)?;
            summary.segments += 1;
        }
        if eof {
            break;
        }
        audio.drain(..WINDOW_STEP);
        offset += WINDOW_STEP as u64;
    }
    if summary.duration_samples == 0 {
        return Err(Error::InvalidAudio("recording contains no decoded audio"));
    }
    if let Some(segment) = stitcher.finish() {
        emit(segment)?;
        summary.segments += 1;
    }
    summary.context_audio = context.and_then(|mut context| context.finish());
    Ok(summary)
}

struct RecordingDecoder {
    pcm: ChildStdout,
    process: Option<Child>,
    slot: Option<Arc<OwnedSemaphorePermit>>,
    bytes: Box<[u8; READ_BYTES]>,
}

impl RecordingDecoder {
    fn start(mut file: File, byte_limit: u64, slot: Arc<OwnedSemaphorePermit>) -> Result<Self> {
        let metadata = file.metadata().map_err(Error::Resource)?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > byte_limit {
            return Err(Error::InvalidAudio(
                "expected a nonempty regular file within the configured byte limit",
            ));
        }
        file.rewind().map_err(Error::Resource)?;
        let mut process = Command::new("prlimit")
            .args([DECODER_ADDRESS_LIMIT, "--", "ffmpeg"])
            .args([
                "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
                "-max_alloc", "67108864", "-max_streams", "16", "-protocol_whitelist", "fd,pipe",
                "-format_whitelist", "wav,mp3,flac,ogg,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,aac,avi,mpegts,mpeg,asf,flv,aiff",
                "-threads", "1", "-i", "fd:", "-map", "0:a:0", "-vn", "-sn", "-dn",
                "-ac", "1", "-ar", &SAMPLE_RATE.to_string(), "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1",
            ])
            .stdin(file)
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

    async fn fill(&mut self, audio: &mut Vec<f32>) -> Result<bool> {
        let mut remainder = 0;
        while audio.len() < MAX_WINDOW_SAMPLES {
            let limit = self.bytes.len().min((MAX_WINDOW_SAMPLES - audio.len()) * 4);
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
                    return Err(Error::RecordingDecode(io::Error::other(format!(
                        "FFmpeg exited with {status}"
                    ))));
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

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::{io::Write, process::Command};

    use crate::{
        parakeet::Recognition,
        scheduler::{Scheduler, Work},
        Limits,
    };

    use super::*;

    fn wav(seconds: u32) -> File {
        let length = seconds * SAMPLE_RATE * 2;
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"RIFF").unwrap();
        file.write_all(&(length + 36).to_le_bytes()).unwrap();
        file.write_all(b"WAVEfmt ").unwrap();
        file.write_all(&[16, 0, 0, 0, 1, 0, 1, 0]).unwrap();
        file.write_all(&SAMPLE_RATE.to_le_bytes()).unwrap();
        file.write_all(&(SAMPLE_RATE * 2).to_le_bytes()).unwrap();
        file.write_all(&[2, 0, 16, 0]).unwrap();
        file.write_all(b"data").unwrap();
        file.write_all(&length.to_le_bytes()).unwrap();
        file.set_len(u64::from(length) + 44).unwrap();
        file
    }

    #[tokio::test]
    async fn a_long_file_is_decoded_in_bounded_windows_and_reports_the_full_duration() {
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|samples: &[f32]| {
                assert!(samples.len() <= MAX_WINDOW_SAMPLES);
                Ok(Recognition {
                    text: "one".into(),
                    tokens: vec!["one".into()],
                    offsets: vec![0],
                })
            })
        })
        .unwrap();
        let mut texts = Vec::new();
        let admission = scheduler.admit(Work::Recording).unwrap();
        let summary = transcribe(admission, wav(45), 10_000_000, true, |segment| {
            texts.push(segment);
            Ok(())
        })
        .await
        .unwrap();
        assert_eq!(summary.duration_samples, 45 * u64::from(SAMPLE_RATE));
        assert!(summary.context_audio.is_none());
        assert_eq!(summary.segments, texts.len() as u64);
        assert!(!texts.is_empty());
        assert!(texts
            .windows(2)
            .all(|pair| pair[0].end_sample <= pair[1].start_sample));
        assert_eq!(scheduler.load().recordings, 0);
    }

    #[tokio::test]
    async fn a_seekable_m4a_with_metadata_at_the_end_decodes_without_client_conversion() {
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("recording.m4a");
        assert!(Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=16000:duration=1",
                "-c:a",
                "aac"
            ])
            .arg(&destination)
            .status()
            .unwrap()
            .success());
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|samples: &[f32]| {
                assert!(samples.iter().any(|sample| sample.abs() > 0.01));
                Ok(Recognition {
                    text: "decoded".into(),
                    tokens: vec!["decoded".into()],
                    offsets: vec![0],
                })
            })
        })
        .unwrap();
        let mut transcript = None;
        let admission = scheduler.admit(Work::Recording).unwrap();
        let summary = transcribe(
            admission,
            File::open(destination).unwrap(),
            10_000_000,
            true,
            |segment| {
                transcript = Some(segment);
                Ok(())
            },
        )
        .await
        .unwrap();
        assert!(summary.duration_samples >= u64::from(SAMPLE_RATE));
        let captured = summary.context_audio.unwrap();
        assert_eq!(captured.start_sample, 0);
        assert_eq!(captured.pcm.len() as u64, summary.duration_samples);
        assert!(captured
            .pcm
            .iter()
            .any(|sample| sample.unsigned_abs() > 300));
        assert_eq!(transcript.unwrap().text, "decoded");
    }
}
