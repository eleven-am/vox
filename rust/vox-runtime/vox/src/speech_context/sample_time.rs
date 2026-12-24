//! Positions in 16 kHz audio, as the samples the models read and as the
//! milliseconds the observations report.

/// The sample rate every speech-context model reads.
pub(super) const SAMPLE_RATE: usize = 16_000;

const _: () = assert!(
    SAMPLE_RATE == vox_sensevoice::SAMPLE_RATE && SAMPLE_RATE == vox_stt::SAMPLE_RATE as usize
);

/// A sample position in whole milliseconds, with halves rounded to even.
pub(super) fn sample_ms(sample: usize) -> u64 {
    (sample as f64 / SAMPLE_RATE as f64 * 1000.0).round_ties_even() as u64
}
