//! The audio of one analysis and the file the worker reads it from.

use std::{
    io::{self, Write},
    path::Path,
};

use vox_stt::{ContextAudio, RecordingContextAudio, SAMPLE_RATE};

/// Turn audio from a live stream, or a whole recording.
pub(super) enum AnalysisAudio {
    Live(ContextAudio),
    Recording(RecordingContextAudio),
}

/// The file handed to the worker: a temporary WAV of turn audio, or the
/// recording's own file.
pub(super) enum AnalysisFile {
    Live(tempfile::NamedTempFile),
    Recording(RecordingContextAudio),
}

impl AnalysisAudio {
    /// The first sample and the sample count of the audio.
    pub(super) fn sample_span(&self) -> (u64, u64) {
        match self {
            Self::Live(audio) => (audio.start_sample, audio.pcm.len() as u64),
            Self::Recording(audio) => (0, audio.samples()),
        }
    }

    /// The file the worker reads, writing turn audio to a temporary WAV.
    pub(super) async fn prepare(self) -> io::Result<AnalysisFile> {
        match self {
            Self::Live(audio) => tokio::task::spawn_blocking(move || write_audio(&audio.pcm))
                .await
                .map_err(io::Error::other)?
                .map(AnalysisFile::Live),
            Self::Recording(audio) => Ok(AnalysisFile::Recording(audio)),
        }
    }
}

impl AnalysisFile {
    /// The path handed to the worker.
    pub(super) fn path(&self) -> &Path {
        match self {
            Self::Live(file) => file.path(),
            Self::Recording(file) => file.path(),
        }
    }

    /// Whether the file is a whole recording rather than turn audio.
    pub(super) fn is_recording(&self) -> bool {
        matches!(self, Self::Recording(_))
    }
}

fn write_audio(pcm: &[i16]) -> io::Result<tempfile::NamedTempFile> {
    let mut file = tempfile::Builder::new().suffix(".wav").tempfile()?;
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(file.as_file_mut(), spec).map_err(io::Error::other)?;
    for &sample in pcm {
        writer.write_sample(sample).map_err(io::Error::other)?;
    }
    writer.finalize().map_err(io::Error::other)?;
    file.as_file_mut().flush()?;
    Ok(file)
}
