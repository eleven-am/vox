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
    sync::{watch, OwnedSemaphorePermit},
    time::timeout,
};

use crate::{
    context_audio::{RecordingCapture, RecordingContextAudio},
    scheduler::Admission,
    stitch::{Stitcher, Window, OVERLAP_SAMPLES},
    Error, RecordingOptions, Result, TranscriptSegment, MAX_WINDOW_SAMPLES, SAMPLE_RATE,
};

const MIN_DECODE_SAMPLES: usize = SAMPLE_RATE as usize / 4;
const READ_BYTES: usize = 16 * 1024;
const DECODER_IDLE_LIMIT: Duration = Duration::from_secs(30);
const DECODER_ADDRESS_LIMIT: &str = "--as=1073741824";
const RECORDING_FORMATS: &str =
    "wav,mp3,flac,ogg,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,aac,avi,mpegts,mpeg,asf,flv,aiff";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecordingFormat(&'static str);

impl RecordingFormat {
    pub fn from_hint(hint: &str) -> Option<Self> {
        let hint = hint.trim().to_ascii_lowercase();
        let demuxer = match hint.as_str() {
            "x-wav" | "wave" | "vnd.wave" => "wav",
            "x-flac" => "flac",
            "mp4" | "m4a" | "x-m4a" | "3gp" | "3g2" | "mj2" | "quicktime" => "mov",
            "x-matroska" | "webm" => "matroska",
            "vnd.dlna.mpeg-tts" | "mp2t" => "mpegts",
            "x-aiff" => "aiff",
            _ => hint.as_str(),
        };
        RECORDING_FORMATS
            .split(',')
            .find(|format| *format == demuxer)
            .map(Self)
    }
}

#[derive(Debug)]
pub struct RecordingSummary {
    pub duration_samples: u64,
    pub segments: u64,
    pub context_audio: Option<RecordingContextAudio>,
}

pub(crate) async fn transcribe(
    admission: Admission,
    file: File,
    byte_limit: u64,
    options: RecordingOptions,
    mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
) -> Result<RecordingSummary> {
    let mut decoder =
        RecordingDecoder::start(file, byte_limit, admission.hold_slot(), options.format)?;
    let mut windows =
        RecordingWindows::new(admission, options, MAX_WINDOW_SAMPLES, OVERLAP_SAMPLES);
    loop {
        let target = windows.window_samples;
        if decoder.fill(&mut windows.audio, target).await? {
            return windows.finish(emit).await;
        }
        windows.commit(&mut emit).await?;
    }
}

pub(crate) struct RecordingWindows {
    admission: Admission,
    stitcher: Stitcher,
    context: Option<RecordingCapture>,
    start_capture: bool,
    summary: RecordingSummary,
    audio: Vec<f32>,
    window_samples: usize,
    overlap_samples: usize,
    offset: u64,
}

impl RecordingWindows {
    pub(crate) fn closed(&self) -> watch::Receiver<bool> {
        self.admission.closed()
    }

    pub(crate) fn hold_slot(&self) -> Arc<OwnedSemaphorePermit> {
        self.admission.hold_slot()
    }

    pub(crate) fn new(
        admission: Admission,
        options: RecordingOptions,
        window_samples: usize,
        overlap_samples: usize,
    ) -> Self {
        Self {
            admission,
            stitcher: Stitcher::recording(options.word_timestamps),
            context: None,
            start_capture: options.capture_context,
            summary: RecordingSummary {
                duration_samples: 0,
                segments: 0,
                context_audio: None,
            },
            audio: Vec::with_capacity(window_samples),
            window_samples,
            overlap_samples,
            offset: 0,
        }
    }

    pub(crate) async fn push(
        &mut self,
        mut samples: &[f32],
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        while !samples.is_empty() {
            let take = samples.len().min(self.window_samples - self.audio.len());
            self.audio.extend_from_slice(&samples[..take]);
            samples = &samples[take..];
            if self.audio.len() == self.window_samples {
                self.commit(&mut emit).await?;
            }
        }
        Ok(())
    }

    async fn commit(
        &mut self,
        emit: &mut impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        self.decode(emit).await?;
        let step = self.audio.len() - self.overlap_samples;
        self.audio.drain(..step);
        self.offset += step as u64;
        Ok(())
    }

    pub(crate) fn decoded_samples(&self) -> u64 {
        self.summary.duration_samples
    }

    pub(crate) async fn commit_pending(
        &mut self,
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        self.commit(&mut emit).await
    }

    async fn decode(
        &mut self,
        emit: &mut impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<()> {
        let end = self.offset + self.audio.len() as u64;
        if end <= self.summary.duration_samples {
            return Ok(());
        }
        let mut samples = self.audio.clone();
        if std::mem::take(&mut self.start_capture) {
            self.context = RecordingCapture::start().await;
        }
        if let Some(context) = self.context.take() {
            match context.append(self.offset, samples).await {
                Ok((capture, decode)) => {
                    self.context = capture;
                    samples = decode;
                }
                Err(_) => samples = self.audio.clone(),
            }
        }
        samples.resize(samples.len().max(MIN_DECODE_SAMPLES), 0.0);
        let decoded = self.admission.decode_recording(samples).await?;
        let window = Window::from_recognition(decoded, self.offset, end);
        if let Some(segment) = self.stitcher.push(window)? {
            emit(segment)?;
            self.summary.segments += 1;
        }
        self.summary.duration_samples = end;
        Ok(())
    }

    pub(crate) async fn finish(
        mut self,
        mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
    ) -> Result<RecordingSummary> {
        self.decode(&mut emit).await?;
        if self.summary.duration_samples == 0 {
            return Err(Error::InvalidAudio("recording contains no decoded audio"));
        }
        if let Some(segment) = self.stitcher.finish()? {
            emit(segment)?;
            self.summary.segments += 1;
        }
        if let Some(context) = self.context {
            self.summary.context_audio = context.finish().await;
        }
        Ok(self.summary)
    }
}

struct RecordingDecoder {
    pcm: ChildStdout,
    process: Option<Child>,
    slot: Option<Arc<OwnedSemaphorePermit>>,
    bytes: Box<[u8; READ_BYTES]>,
}

impl RecordingDecoder {
    fn start(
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

    async fn fill(&mut self, audio: &mut Vec<f32>, target: usize) -> Result<bool> {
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

pub async fn decode_audio_chunk(
    data: &[u8],
    slot: Arc<OwnedSemaphorePermit>,
    format: Option<RecordingFormat>,
    sample_limit: usize,
) -> Result<Vec<f32>> {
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

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::{
        io::{Read, Write},
        process::Command,
    };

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
    async fn encoded_messages_decode_independently_and_reject_excess_samples() {
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|_: &[f32]| panic!("a container decoder must not run Parakeet"))
        })
        .unwrap();
        let admission = scheduler.admit(Work::Recording).unwrap();
        let mut fixture = wav(1);
        fixture.rewind().unwrap();
        let mut bytes = Vec::new();
        fixture.read_to_end(&mut bytes).unwrap();
        let wav = RecordingFormat::from_hint("wav").unwrap();
        for _ in 0..2 {
            let samples = decode_audio_chunk(
                &bytes,
                admission.hold_slot(),
                Some(wav),
                SAMPLE_RATE as usize,
            )
            .await
            .unwrap();
            assert_eq!(samples.len(), SAMPLE_RATE as usize);
        }
        let limit = decode_audio_chunk(
            &bytes,
            admission.hold_slot(),
            Some(wav),
            SAMPLE_RATE as usize - 1,
        )
        .await;
        assert!(matches!(limit, Err(Error::InvalidAudio(_))));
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
                    durations: Vec::new(),
                })
            })
        })
        .unwrap();
        let mut texts = Vec::new();
        let admission = scheduler.admit(Work::Recording).unwrap();
        let options = RecordingOptions {
            capture_context: true,
            word_timestamps: true,
            ..Default::default()
        };
        let summary = transcribe(admission, wav(45), 10_000_000, options, |segment| {
            texts.push(segment);
            Ok(())
        })
        .await
        .unwrap();
        assert_eq!(summary.duration_samples, 45 * u64::from(SAMPLE_RATE));
        let captured = summary.context_audio.unwrap();
        assert_eq!(captured.samples(), summary.duration_samples);
        let wave = hound::WavReader::open(captured.path()).unwrap();
        assert_eq!(u64::from(wave.duration()), summary.duration_samples);
        assert_eq!(summary.segments, texts.len() as u64);
        assert!(!texts.is_empty());
        assert!(texts
            .iter()
            .all(|segment| segment.words.len() == 1 && segment.words[0].text == "one"));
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
                    durations: Vec::new(),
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
            RecordingOptions {
                capture_context: true,
                format: RecordingFormat::from_hint("m4a"),
                ..Default::default()
            },
            |segment| {
                transcript = Some(segment);
                Ok(())
            },
        )
        .await
        .unwrap();
        assert!(summary.duration_samples >= u64::from(SAMPLE_RATE));
        let captured = summary.context_audio.unwrap();
        assert_eq!(captured.samples(), summary.duration_samples);
        let mut wave = hound::WavReader::open(captured.path()).unwrap();
        assert!(wave
            .samples::<i16>()
            .any(|sample| sample.unwrap().unsigned_abs() > 300));
        assert_eq!(transcript.unwrap().text, "decoded");
    }

    #[test]
    fn decoder_hints_resolve_only_whitelisted_containers() {
        assert_eq!(
            RecordingFormat::from_hint("M4A"),
            Some(RecordingFormat("mov"))
        );
        assert_eq!(
            RecordingFormat::from_hint("x-wav"),
            Some(RecordingFormat("wav"))
        );
        assert_eq!(
            RecordingFormat::from_hint("webm"),
            Some(RecordingFormat("matroska"))
        );
        assert_eq!(RecordingFormat::from_hint("concat"), None);
        assert_eq!(RecordingFormat::from_hint("s16le"), None);
    }

    #[tokio::test]
    async fn a_wrong_explicit_container_fails_before_recognition() {
        let scheduler = Scheduler::start(Limits::default(), || {
            Ok(|_: &[f32]| panic!("a malformed recording must not be sent to Parakeet"))
        })
        .unwrap();
        let admission = scheduler.admit(Work::Recording).unwrap();
        let result = transcribe(
            admission,
            wav(1),
            100_000,
            RecordingOptions {
                format: RecordingFormat::from_hint("flac"),
                ..Default::default()
            },
            |_| panic!("a malformed recording must not emit a transcript"),
        )
        .await;
        assert!(matches!(
            result,
            Err(Error::RecordingDecode(_)) | Err(Error::InvalidAudio(_))
        ));
    }
}
