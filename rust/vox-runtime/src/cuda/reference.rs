use std::io::{self, BufRead, Read};

use serde::{Deserialize, Serialize};

const MAX_HEADER_BYTES: u64 = 80 * 1024;
const MAX_TEXT_BYTES: usize = 180 * 64;

pub const MAX_REFERENCE_BYTES: usize = 512 * 1024;
pub const MAX_REFERENCE_SECONDS: usize = 3;
pub const MAX_REFERENCE_SAMPLES: usize = MAX_REFERENCE_SECONDS * 48_000;

#[derive(Deserialize, Serialize)]
struct Header {
    text: String,
    speed: f32,
    sample_rate: u32,
    sample_count: usize,
}

pub struct ReferenceRequest {
    pub text: String,
    pub speed: f32,
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

pub fn validate_reference(rate: u32, samples: &[f32]) -> io::Result<()> {
    if !valid_length(rate, samples.len())
        || samples
            .iter()
            .any(|sample| !sample.is_finite() || sample.abs() > 1.0)
        || !samples.iter().any(|sample| sample.abs() > 0.0001)
    {
        return Err(io::Error::other(
            "expected 1–3 seconds of finite, audible reference audio at 8–48 kHz",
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
    {
        return Err(io::Error::other("invalid reference synthesis request"));
    }
    Ok(())
}

pub fn encode_reference_request(
    text: String,
    speed: f32,
    sample_rate: u32,
    samples: &[f32],
) -> io::Result<Vec<u8>> {
    let header = Header {
        text,
        speed,
        sample_rate,
        sample_count: samples.len(),
    };
    validate_header(&header)?;
    let mut payload = serde_json::to_vec(&header).map_err(io::Error::other)?;
    payload.push(b'\n');
    payload.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
    Ok(payload)
}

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
        .chunks_exact(4)
        .map(|pcm| f32::from_le_bytes(pcm.try_into().unwrap()))
        .collect();
    validate_reference(header.sample_rate, &samples)?;
    Ok(Some(ReferenceRequest {
        text: header.text,
        speed: header.speed,
        sample_rate: header.sample_rate,
        samples,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_protocol_preserves_two_framed_requests_and_rejects_truncation() {
        let samples = vec![0.1; 16_000];
        let payload =
            encode_reference_request("First sentence.".into(), 1.0, 16_000, &samples).unwrap();
        let twice = [payload.as_slice(), payload.as_slice()].concat();
        let mut reader = twice.as_slice();
        for _ in 0..2 {
            let request = read_reference_request(&mut reader).unwrap().unwrap();
            assert_eq!(request.text, "First sentence.");
            assert_eq!(request.samples, samples);
        }
        assert!(read_reference_request(&mut reader).unwrap().is_none());
        assert!(read_reference_request(&mut &payload[..payload.len() - 1]).is_err());
    }

    #[test]
    fn invalid_length_is_rejected_before_reading_the_pcm() {
        let mut reader = &b"{\"text\":\"Hi!\",\"speed\":1.0,\"sample_rate\":16000,\"sample_count\":1000000000}\n"[..];
        assert!(read_reference_request(&mut reader).is_err());
    }
}
