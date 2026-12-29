//! Recording transcription: decoding an uploaded file with FFmpeg (`ffmpeg`)
//! and recognizing it in overlapping windows stitched into segments
//! (`windows`).

mod ffmpeg;
mod tail;
mod windows;

use std::{fs::File, sync::Arc};

use crate::{
    context_audio::RecordingContextAudio, live::Silero, scheduler::Admission,
    stitch::OVERLAP_SAMPLES, RecordingOptions, Result, TranscriptSegment, MAX_WINDOW_SAMPLES,
};

pub use self::ffmpeg::decode_audio_chunk;
pub(crate) use self::{ffmpeg::normalize_encoded, tail::END_TOLERANCE, windows::RecordingWindows};

use self::ffmpeg::RecordingDecoder;

const RECORDING_FORMATS: &str =
    "wav,mp3,flac,ogg,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,aac,avi,mpegts,mpeg,asf,flv,aiff";

/// An FFmpeg demuxer from the recording whitelist.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecordingFormat(&'static str);

impl RecordingFormat {
    /// Resolves a container or MIME subtype hint, such as `x-m4a` or `webm`,
    /// to a whitelisted demuxer; `None` when the hint names no allowed format.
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

/// What a finished recording transcription produced.
#[derive(Debug)]
pub struct RecordingSummary {
    /// Samples decoded, at 16 kHz.
    pub duration_samples: u64,
    /// Transcript segments emitted.
    pub segments: u64,
    /// The captured context audio, when capture was requested.
    pub context_audio: Option<RecordingContextAudio>,
}

/// One admitted file or recording stream and its shared recognition settings.
pub(crate) struct RecordingJob {
    pub(crate) admission: Admission,
    pub(crate) silero: Arc<Silero>,
    pub(crate) byte_limit: u64,
    pub(crate) options: RecordingOptions,
}

#[cfg(test)]
impl RecordingJob {
    pub(crate) fn for_test(
        admission: Admission,
        byte_limit: u64,
        options: RecordingOptions,
    ) -> Self {
        Self {
            admission,
            byte_limit,
            options,
            silero: Arc::new(crate::live::test_silero()),
        }
    }
}

/// Transcribes `file`, calling `emit` for each segment in order.
///
/// Fails with [`crate::Error::InvalidAudio`] for an empty, oversized or
/// silent-to-the-decoder file, and with [`crate::Error::RecordingDecode`]
/// when FFmpeg fails.
pub(crate) async fn transcribe(
    job: RecordingJob,
    file: File,
    mut emit: impl FnMut(TranscriptSegment) -> Result<()>,
) -> Result<RecordingSummary> {
    let mut decoder = RecordingDecoder::start(
        file,
        job.byte_limit,
        job.admission.hold_slot(),
        job.options.format,
    )?;
    let mut windows = RecordingWindows::new(job, MAX_WINDOW_SAMPLES, OVERLAP_SAMPLES);
    loop {
        let target = windows.window_samples;
        if decoder.fill(&mut windows.audio, target).await? {
            return windows.finish(emit).await;
        }
        windows.commit_pending(&mut emit).await?;
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "recording_tests.rs"]
mod tests;
