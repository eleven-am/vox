//! The 16-bit PCM packets a synthesis is turned into before encoding.

use axum::body::Bytes;
use tokio_stream::Stream;
use vox_tts::{Event, Synthesis};

use crate::speech::Error;

/// Sample rate of all synthesized speech audio.
pub(super) const SAMPLE_RATE: u32 = 24_000;

/// The synthesis audio as little-endian 16-bit PCM packets.
///
/// Fails with [`Error::Internal`] for audio at another rate, an invalid
/// sample, or a completion whose sample count does not match the audio.
pub(super) fn packets(mut synthesis: Synthesis) -> impl Stream<Item = Result<Bytes, Error>> + Send {
    async_stream::try_stream! {
        let mut sample_count = 0u64;
        loop {
            match synthesis.next_event().await.map_err(Error::from)? {
                Some(Event::Audio(audio)) if audio.sample_rate == SAMPLE_RATE => {
                    sample_count += audio.samples.len() as u64;
                    yield pcm16_bytes(pcm16_samples(audio.samples)?);
                }
                Some(Event::SpanStarted { .. } | Event::SpanSized { .. }) => (),
                Some(Event::Completed { samples }) if samples > 0 && samples == sample_count => break,
                _ => Err(Error::Internal)?,
            }
        }
    }
}

/// Converts float samples to 16-bit with Python's symmetric clipping.
/// Fails for an empty chunk or a non-finite sample.
pub(in crate::http) fn pcm16_samples(
    samples: Vec<f32>,
) -> Result<impl Iterator<Item = i16>, Error> {
    if samples.is_empty() || samples.iter().any(|sample| !sample.is_finite()) {
        return Err(Error::Internal);
    }
    Ok(samples.into_iter().map(vox_runtime::pcm::f32_to_i16))
}

/// Packs 16-bit samples as little-endian bytes.
pub(in crate::http) fn pcm16_bytes(samples: impl Iterator<Item = i16>) -> Bytes {
    Bytes::from(samples.flat_map(i16::to_le_bytes).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_pcm_uses_python_symmetric_clipping_and_rejects_nonfinite_audio() {
        let samples = pcm16_samples(vec![-2.0, -0.5, 0.0, 0.5, 2.0]).unwrap();
        assert_eq!(
            samples.collect::<Vec<_>>(),
            [-32767, -16383, 0, 16383, 32767]
        );
        assert!(pcm16_samples(vec![f32::NAN]).is_err());
    }
}
