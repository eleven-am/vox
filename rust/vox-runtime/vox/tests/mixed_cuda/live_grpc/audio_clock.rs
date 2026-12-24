//! Frame size, trailing silence and sample-to-time conversions for replayed audio.

use std::time::Duration;
use vox_stt::SAMPLE_RATE;

pub(crate) const FRAME: usize = 320;
pub(crate) const TAIL: usize = SAMPLE_RATE as usize * 5;

pub(crate) fn audio_time(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(SAMPLE_RATE))
}

pub(crate) fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}
