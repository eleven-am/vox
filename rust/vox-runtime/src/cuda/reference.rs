//! Wire protocol for reference-voice synthesis requests sent to the
//! Chatterbox worker, and the limits both sides enforce.

use std::{
    io::{self, BufRead, Read},
    ops::RangeInclusive,
};

use serde::{Deserialize, Serialize};

const MAX_HEADER_BYTES: u64 = 80 * 1024;
const MAX_TEXT_BYTES: usize = 180 * 64;

/// Largest reference WAV accepted for Chatterbox: ten seconds of 48 kHz PCM16 and its header.
pub const MAX_REFERENCE_BYTES: usize = 1024 * 1024;
/// Longest reference Chatterbox conditions on, matching its decoder's ten-second conditioning window.
pub const MAX_REFERENCE_SECONDS: usize = 10;
/// Most reference samples accepted: [`MAX_REFERENCE_SECONDS`] at 48 kHz.
pub const MAX_REFERENCE_SAMPLES: usize = MAX_REFERENCE_SECONDS * 48_000;

/// Accepted range of [`GenerationParams::max_new_tokens`], as in Python Vox.
pub const MAX_NEW_TOKENS: RangeInclusive<u32> = 1..=4096;
/// Accepted range of [`GenerationParams::repetition_penalty`], as in Python Vox.
pub const REPETITION_PENALTY: RangeInclusive<f64> = 0.01..=10.0;

/// Optional Chatterbox speech-token generation settings; an unset field uses
/// the engine default (1024 tokens, penalty 1.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationParams {
    /// Most speech tokens to generate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<u32>,
    /// Penalty applied to repeated speech tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f64>,
}

impl GenerationParams {
    /// Whether no setting is overridden.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Whether every set field lies in its accepted range.
    pub fn is_valid(&self) -> bool {
        self.max_new_tokens
            .is_none_or(|tokens| MAX_NEW_TOKENS.contains(&tokens))
            && self
                .repetition_penalty
                .is_none_or(|penalty| REPETITION_PENALTY.contains(&penalty))
    }
}

#[derive(Deserialize, Serialize)]
struct Header {
    text: String,
    speed: f32,
    sample_rate: u32,
    sample_count: usize,
    #[serde(default, flatten)]
    generation: GenerationParams,
}

/// A decoded reference-voice synthesis request.
pub struct ReferenceRequest {
    /// The text to speak.
    pub text: String,
    /// The speaking rate, 0.5 to 2.0.
    pub speed: f32,
    /// The reference audio's rate in Hz.
    pub sample_rate: u32,
    /// The reference audio.
    pub samples: Vec<f32>,
    /// Speech-token generation settings.
    pub generation: GenerationParams,
}

/// Checks that `samples` is 1 to 10 seconds of finite, audible audio within
/// `[-1.0, 1.0]` at 8 to 48 kHz.
pub fn validate_reference(rate: u32, samples: &[f32]) -> io::Result<()> {
    if !valid_length(rate, samples.len())
        || samples
            .iter()
            .any(|sample| !sample.is_finite() || sample.abs() > 1.0)
        || !samples.iter().any(|sample| sample.abs() > 0.0001)
    {
        return Err(io::Error::other(
            "expected 1–10 seconds of finite, audible reference audio at 8–48 kHz",
        ));
    }
    Ok(())
}

fn valid_length(rate: u32, samples: usize) -> bool {
    (8_000..=48_000).contains(&rate)
        && (rate as usize..=rate as usize * MAX_REFERENCE_SECONDS).contains(&samples)
}

fn validate_header(header: &Header) -> io::Result<()> {
    if header.text.trim().is_empty()
        || header.text.len() > MAX_TEXT_BYTES
        || header.text.contains('\0')
        || !(0.5..=2.0).contains(&header.speed)
        || !valid_length(header.sample_rate, header.sample_count)
        || !header.generation.is_valid()
    {
        return Err(io::Error::other("invalid reference synthesis request"));
    }
    Ok(())
}

/// Encodes a request as a JSON header line followed by the samples as
/// little-endian `f32`. Fails if the header is invalid.
pub fn encode_reference_request(
    text: String,
    speed: f32,
    sample_rate: u32,
    samples: &[f32],
    generation: GenerationParams,
) -> io::Result<Vec<u8>> {
    let header = Header {
        text,
        speed,
        sample_rate,
        sample_count: samples.len(),
        generation,
    };
    validate_header(&header)?;
    let mut payload = serde_json::to_vec(&header).map_err(io::Error::other)?;
    payload.push(b'\n');
    payload.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
    Ok(payload)
}

/// Reads one request written by [`encode_reference_request`], or `None` at
/// end of input. Fails if the request is truncated, oversized or invalid.
pub fn read_reference_request(reader: &mut impl BufRead) -> io::Result<Option<ReferenceRequest>> {
    let mut line = Vec::new();
    if (&mut *reader)
        .take(MAX_HEADER_BYTES + 1)
        .read_until(b'\n', &mut line)?
        == 0
    {
        return Ok(None);
    }
    if line.len() as u64 > MAX_HEADER_BYTES || line.last() != Some(&b'\n') {
        return Err(io::Error::other(
            "incomplete or oversized reference request",
        ));
    }
    let header: Header = serde_json::from_slice(&line).map_err(io::Error::other)?;
    validate_header(&header)?;
    let mut bytes = vec![0; header.sample_count * 4];
    reader.read_exact(&mut bytes)?;
    let samples: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pcm| f32::from_le_bytes(*pcm))
        .collect();
    validate_reference(header.sample_rate, &samples)?;
    Ok(Some(ReferenceRequest {
        text: header.text,
        speed: header.speed,
        sample_rate: header.sample_rate,
        samples,
        generation: header.generation,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_protocol_preserves_two_framed_requests_and_rejects_truncation() {
        let samples = vec![0.1; 16_000];
        let payload = encode_reference_request(
            "First sentence.".into(),
            1.0,
            16_000,
            &samples,
            GenerationParams {
                max_new_tokens: Some(512),
                repetition_penalty: None,
            },
        )
        .unwrap();
        let twice = [payload.as_slice(), payload.as_slice()].concat();
        let mut reader = twice.as_slice();
        for _ in 0..2 {
            let request = read_reference_request(&mut reader).unwrap().unwrap();
            assert_eq!(request.text, "First sentence.");
            assert_eq!(request.samples, samples);
            assert_eq!(request.generation.max_new_tokens, Some(512));
            assert_eq!(request.generation.repetition_penalty, None);
        }
        assert!(read_reference_request(&mut reader).unwrap().is_none());
        assert!(read_reference_request(&mut &payload[..payload.len() - 1]).is_err());
    }

    #[test]
    fn invalid_length_is_rejected_before_reading_the_pcm() {
        let mut reader = &b"{\"text\":\"Hi!\",\"speed\":1.0,\"sample_rate\":16000,\"sample_count\":1000000000}\n"[..];
        assert!(read_reference_request(&mut reader).is_err());
    }

    #[test]
    fn generation_settings_outside_python_ranges_are_rejected() {
        for generation in [
            GenerationParams {
                max_new_tokens: Some(0),
                repetition_penalty: None,
            },
            GenerationParams {
                max_new_tokens: Some(4097),
                repetition_penalty: None,
            },
            GenerationParams {
                max_new_tokens: None,
                repetition_penalty: Some(10.5),
            },
        ] {
            assert!(!generation.is_valid());
            assert!(encode_reference_request(
                "Hi.".into(),
                1.0,
                16_000,
                &[0.1; 16_000],
                generation
            )
            .is_err());
        }
    }
}
