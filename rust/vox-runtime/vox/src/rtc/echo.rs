//! Echo cancellation of the reply audio the browser's microphone picks back
//! up.

use std::sync::Mutex;

use sonora::{config::EchoCanceller, AudioProcessing, Config, StreamConfig};

use super::media::RATE;
use crate::conversation::Error;

const DSP_FRAME: usize = RATE as usize / 100;

/// Removes reply audio that the microphone picks back up.
pub(super) struct EchoCancellerSession {
    processing: Mutex<AudioProcessing>,
}

impl EchoCancellerSession {
    /// A canceller for 48 kHz mono audio in both directions.
    pub(super) fn new() -> Self {
        let format = StreamConfig::new(RATE, 1);
        let processing = AudioProcessing::builder()
            .capture_config(format)
            .render_config(format)
            .config(Config {
                echo_canceller: Some(EchoCanceller::default()),
                ..Config::default()
            })
            .build();
        Self {
            processing: Mutex::new(processing),
        }
    }

    /// Feeds audio sent to the browser as the echo reference.
    pub(super) fn remember_playout(&self, samples: &[i16]) -> Result<(), Error> {
        let mut processing = self.processing.lock().map_err(|_| unavailable())?;
        let mut unused = [0; DSP_FRAME];
        for frame in samples.chunks(DSP_FRAME) {
            processing
                .process_render_i16(frame, &mut unused)
                .map_err(|_| unavailable())?;
        }
        Ok(())
    }

    /// The microphone audio with the reply's echo removed, same length.
    pub(super) fn clean_mic(&self, samples: &[i16]) -> Result<Vec<i16>, Error> {
        let mut processing = self.processing.lock().map_err(|_| unavailable())?;
        let mut clean = Vec::with_capacity(samples.len());
        let mut output = [0; DSP_FRAME];
        for frame in samples.chunks(DSP_FRAME) {
            if frame.len() < DSP_FRAME {
                let mut padded = [0; DSP_FRAME];
                padded[..frame.len()].copy_from_slice(frame);
                processing
                    .process_capture_i16(&padded, &mut output)
                    .map_err(|_| unavailable())?;
            } else {
                processing
                    .process_capture_i16(frame, &mut output)
                    .map_err(|_| unavailable())?;
            }
            clean.extend_from_slice(&output[..frame.len()]);
        }
        Ok(clean)
    }
}

fn unavailable() -> Error {
    Error::Internal("RTC acoustic echo processing failed".into())
}
