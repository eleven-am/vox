//! Reference audio preparation: checks a recording's length, rate and
//! levels, and picks the loudest excerpt Chatterbox can clone from, encoded
//! as 16-bit mono WAV.

use std::io::{self, Cursor};

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

const MAX_CHANNELS: u16 = 8;
const MIN_RATE: u32 = 8_000;
const MAX_RATE: u32 = 48_000;
const MIN_SECONDS: u32 = 1;
/// Longest reference recording accepted, in seconds.
pub(super) const MAX_SOURCE_SECONDS: u32 = 30;
const MAX_IMPORT_SECONDS: u32 = vox_runtime::cuda::reference::MAX_REFERENCE_SECONDS as u32;
const MIN_REFERENCE_RMS: f64 = 0.001;
const CLIP_THRESHOLD: f32 = 0.99;
const MAX_CLIPPED_FRACTION: f64 = 0.01;
const PREPARED_PEAK_CEILING: f32 = 0.98;

/// Prepares the reference excerpt of a WAV file of 1–30 seconds at
/// 8–48 kHz with up to eight channels, mixed down to mono.
pub(super) fn prepare_reference(wav: &[u8]) -> io::Result<Vec<u8>> {
    let mut reader =
        WavReader::new(Cursor::new(wav)).map_err(|_| invalid("Invalid reference WAV"))?;
    let spec = reader.spec();
    if !(1..=MAX_CHANNELS).contains(&spec.channels)
        || !(MIN_RATE..=MAX_RATE).contains(&spec.sample_rate)
        || !(spec.sample_rate * MIN_SECONDS..=spec.sample_rate * MAX_SOURCE_SECONDS)
            .contains(&reader.duration())
    {
        return Err(invalid(
            "Expected 1–30 seconds of WAV at 8–48 kHz, with at most eight channels",
        ));
    }
    let samples = match spec.sample_format {
        SampleFormat::Float => mono_samples(reader.samples::<f32>(), spec, |sample| sample)?,
        SampleFormat::Int => {
            let scale = 2.0_f32.powi(i32::from(spec.bits_per_sample) - 1);
            mono_samples(reader.samples::<i32>(), spec, |sample| {
                sample as f32 / scale
            })?
        }
    };
    prepare_samples(&samples, spec.sample_rate)
}

/// Prepares the reference excerpt of 1–30 seconds of mono `samples` at
/// `rate`. Fails for silent or heavily clipped audio.
pub(super) fn prepare_samples(samples: &[f32], rate: u32) -> io::Result<Vec<u8>> {
    if !(MIN_RATE..=MAX_RATE).contains(&rate)
        || !(rate as usize..=rate as usize * MAX_SOURCE_SECONDS as usize).contains(&samples.len())
        || samples.iter().any(|sample| !sample.is_finite())
    {
        return Err(invalid(
            "Expected 1–30 seconds of finite reference audio at 8–48 kHz",
        ));
    }
    validate_source_levels(samples)?;
    let clip = reference_excerpt(samples, rate)?;
    encode_pcm16(clip, rate)
}

fn validate_source_levels(samples: &[f32]) -> io::Result<()> {
    let power = samples
        .iter()
        .map(|sample| f64::from(*sample).powi(2))
        .sum::<f64>();
    let clipped = samples
        .iter()
        .filter(|sample| sample.abs() >= CLIP_THRESHOLD)
        .count();
    if samples.is_empty() || power < MIN_REFERENCE_RMS.powi(2) * samples.len() as f64 {
        return Err(invalid("Reference audio is effectively silent"));
    }
    if clipped as f64 > MAX_CLIPPED_FRACTION * samples.len() as f64 {
        return Err(invalid("Reference audio is heavily clipped"));
    }
    Ok(())
}

fn mono_samples<T>(
    samples: impl Iterator<Item = hound::Result<T>>,
    spec: WavSpec,
    convert: impl Fn(T) -> f32,
) -> io::Result<Vec<f32>> {
    let mut mono = Vec::new();
    let mut sum = 0.0_f64;
    let channels = usize::from(spec.channels);
    let mut pending = 0;
    for sample in samples {
        let sample = convert(sample.map_err(|_| invalid("Invalid or truncated reference WAV"))?);
        if !sample.is_finite() {
            return Err(invalid("Reference WAV has non-finite samples"));
        }
        sum += f64::from(sample);
        pending += 1;
        if pending == channels {
            mono.push((sum / channels as f64) as f32);
            sum = 0.0;
            pending = 0;
        }
    }
    if pending != 0 {
        return Err(invalid("Reference WAV contains an incomplete frame"));
    }
    Ok(mono)
}

fn reference_excerpt(samples: &[f32], rate: u32) -> io::Result<&[f32]> {
    let width = samples
        .len()
        .min(rate as usize * MAX_IMPORT_SECONDS as usize);
    if width == 0 {
        return Err(invalid("Reference WAV is empty"));
    }
    let energy = |sample: f32| f64::from(sample).powi(2);
    let mut power: f64 = samples[..width].iter().copied().map(energy).sum();
    let mut best = (0, power);
    for index in width..samples.len() {
        power += energy(samples[index]) - energy(samples[index - width]);
        if power > best.1 {
            best = (index + 1 - width, power);
        }
    }
    Ok(&samples[best.0..best.0 + width])
}

fn encode_pcm16(samples: &[f32], sample_rate: u32) -> io::Result<Vec<u8>> {
    let wav = encode_wave(samples, sample_rate)?;
    vox_tts::decode_reference_wav(&wav)
        .map_err(|_| invalid("Prepared reference is not audible in PCM16"))?;
    Ok(wav)
}

/// Encodes `samples` as 16-bit mono WAV, scaled down when they reach the
/// clipping threshold.
pub(super) fn encode_wave(samples: &[f32], sample_rate: u32) -> io::Result<Vec<u8>> {
    let mut wav = Cursor::new(Vec::new());
    let mut writer = WavWriter::new(
        &mut wav,
        WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        },
    )
    .map_err(io::Error::other)?;
    let peak = samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    let gain = if peak >= CLIP_THRESHOLD {
        PREPARED_PEAK_CEILING / peak
    } else {
        1.0
    };
    for sample in samples {
        writer
            .write_sample(vox_runtime::pcm::f32_to_i16_lossless(sample * gain))
            .map_err(io::Error::other)?;
    }
    writer.finalize().map_err(io::Error::other)?;
    Ok(wav.into_inner())
}

/// An [`io::ErrorKind::InvalidData`] error with `message`.
pub(super) fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_source_levels_reject_single_impulses_and_clipped_audio() {
        let mut samples = vec![0.0; 16_000];
        samples[0] = 0.05;
        assert!(validate_source_levels(&samples).is_err());
        assert!(validate_source_levels(&[1.0; 160]).is_err());
        assert!(validate_source_levels(&[0.01; 160]).is_ok());
    }

    #[test]
    fn a_valid_float_overshoot_is_attenuated_only_in_the_prepared_reference() {
        let mut samples = vec![0.05; 16_000 * 4];
        samples[0] = 1.1;
        validate_source_levels(&samples).unwrap();
        let clip = reference_excerpt(&samples, 16_000).unwrap();
        let wav = encode_pcm16(clip, 16_000).unwrap();
        let reference = vox_tts::decode_reference_wav(&wav).unwrap();
        assert_eq!(samples[0], 1.1);
        assert!(reference.samples[0] < CLIP_THRESHOLD && reference.samples[0] > 0.95);
    }
}
