use std::{fs, io::Cursor, path::Path, sync::Arc};

use vox_runtime::cuda::reference::{validate_reference, MAX_REFERENCE_SAMPLES};

use crate::{Error, ReferenceVoice, Result};

pub use vox_runtime::cuda::reference::MAX_REFERENCE_BYTES;

pub fn read_reference_wav(path: &Path) -> Result<ReferenceVoice> {
    let metadata = fs::symlink_metadata(path).map_err(crate::worker_support::model_error)?;
    if !metadata.file_type().is_file() || metadata.len() > MAX_REFERENCE_BYTES as u64 {
        return Err(Error::Invalid(
            "reference WAV must be a regular file no larger than 512 KiB",
        ));
    }
    let wav = fs::read(path).map_err(crate::worker_support::model_error)?;
    decode_reference_wav(&wav)
}

pub fn decode_reference_wav(wav: &[u8]) -> Result<ReferenceVoice> {
    const INVALID_WAV: &str =
        "Expected a mono PCM16 WAV with 1–3 seconds of audible audio at 8–48 kHz";
    if wav.len() > MAX_REFERENCE_BYTES {
        return Err(Error::Invalid("Voice reference WAV exceeds 512 KiB"));
    }
    let mut reader =
        hound::WavReader::new(Cursor::new(wav)).map_err(|_| Error::Invalid(INVALID_WAV))?;
    let spec = reader.spec();
    if spec.channels != 1
        || spec.sample_format != hound::SampleFormat::Int
        || spec.bits_per_sample != 16
        || reader.duration() as usize > MAX_REFERENCE_SAMPLES
    {
        return Err(Error::Invalid(INVALID_WAV));
    }
    let samples = reader
        .samples::<i16>()
        .map(|sample| sample.map(|sample| f32::from(sample) / 32768.0))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| Error::Invalid("Voice reference contains truncated PCM"))?;
    validate_reference(spec.sample_rate, &samples).map_err(|_| Error::Invalid(INVALID_WAV))?;
    Ok(ReferenceVoice {
        samples: Arc::from(samples),
        sample_rate: spec.sample_rate,
        transcript: None,
    })
}
