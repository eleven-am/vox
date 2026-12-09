use std::io;

use crate::Error;

#[derive(Default)]
pub(crate) struct TransportRecovery {
    spent: bool,
}

impl TransportRecovery {
    pub(crate) fn allow_restart(&mut self, ended: bool) -> bool {
        if ended && !self.spent {
            self.spent = true;
            true
        } else {
            false
        }
    }
}

pub(crate) fn valid_pcm(samples: &[f32], max_samples: usize) -> bool {
    !samples.is_empty()
        && samples.len() <= max_samples
        && samples.iter().all(|sample| sample.is_finite())
        && samples.iter().any(|sample| sample.abs() > 0.0001)
}

pub(crate) fn model_error(error: io::Error) -> Error {
    Error::Model(error.to_string())
}
