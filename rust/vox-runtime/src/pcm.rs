//! The single conversion between 16-bit PCM samples and normalized `f32` audio.
//!
//! The scales match Python Vox (`vox.streaming.codecs`): decoding divides by
//! 32768, so every `i16` maps into `[-1.0, 1.0)`, and encoding clips to
//! `[-1.0, 1.0]` and multiplies by 32767, so the clipped range maps
//! symmetrically onto `[-32767, 32767]`. That encoding is not the inverse of
//! decoding; audio that came from 16-bit PCM and must be stored again
//! unchanged uses [`f32_to_i16_lossless`] instead.

/// Converts one 16-bit PCM sample to normalized audio: `sample / 32768`.
///
/// The result is exact and lies in `[-1.0, 1.0)`; `i16::MIN` maps to `-1.0`.
pub fn i16_to_f32(sample: i16) -> f32 {
    f32::from(sample) / 32768.0
}

/// Converts one normalized sample to 16-bit PCM.
///
/// The sample is clipped to `[-1.0, 1.0]`, multiplied by 32767 and truncated
/// toward zero, as NumPy's `astype(np.int16)` does, so the output lies in
/// `[-32767, 32767]`. `NaN` converts to `0`.
pub fn f32_to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0) as i16
}

/// Converts one normalized sample to 16-bit PCM as the exact inverse of [`i16_to_f32`].
///
/// The sample is multiplied by 32768, rounded to the nearest integer and
/// clipped to `[-32768, 32767]`, so every decoded `i16` is reproduced
/// unchanged. `NaN` converts to `0`.
pub fn f32_to_i16_lossless(sample: f32) -> i16 {
    (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoding_divides_by_32768_and_keeps_the_extremes_inside_unit_range() {
        assert_eq!(i16_to_f32(i16::MIN), -1.0);
        assert_eq!(i16_to_f32(0), 0.0);
        assert_eq!(i16_to_f32(16_384), 0.5);
        assert_eq!(i16_to_f32(i16::MAX), 32_767.0 / 32_768.0);
    }

    #[test]
    fn encoding_clips_symmetrically_and_truncates_toward_zero() {
        assert_eq!(
            [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0].map(f32_to_i16),
            [-32_767, -32_767, -16_383, 0, 16_383, 32_767, 32_767]
        );
        assert_eq!(f32_to_i16(f32::INFINITY), 32_767);
        assert_eq!(f32_to_i16(f32::NEG_INFINITY), -32_767);
        assert_eq!(f32_to_i16(f32::NAN), 0);
    }

    #[test]
    fn a_decoded_sample_encodes_back_within_one_step() {
        for sample in [i16::MIN + 1, -12_345, -1, 0, 1, 12_345, i16::MAX] {
            let round_trip = f32_to_i16(i16_to_f32(sample));
            assert!(
                (i32::from(round_trip) - i32::from(sample)).abs() <= 1,
                "{sample} returned as {round_trip}"
            );
        }
        assert_eq!(f32_to_i16(i16_to_f32(i16::MIN)), -32_767);
    }

    #[test]
    fn lossless_encoding_reproduces_every_decoded_sample() {
        for sample in i16::MIN..=i16::MAX {
            assert_eq!(f32_to_i16_lossless(i16_to_f32(sample)), sample);
        }
    }

    #[test]
    fn lossless_encoding_rounds_and_clips_to_the_full_range() {
        assert_eq!(
            [-2.0, -1.0, 0.000_02, 0.5, 1.0, 2.0].map(f32_to_i16_lossless),
            [-32_768, -32_768, 1, 16_384, 32_767, 32_767]
        );
        assert_eq!(f32_to_i16_lossless(f32::NAN), 0);
    }
}
