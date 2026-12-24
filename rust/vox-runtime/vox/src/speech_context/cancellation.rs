//! The signal that stops one analysis between model windows.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use super::model_error::ModelError;

/// A cancellation flag shared by an analysis and whoever may stop it; clones
/// share the flag.
#[derive(Clone, Default)]
pub(super) struct Cancellation {
    cancelled: Arc<AtomicBool>,
}

impl Cancellation {
    /// Asks the analysis to stop at its next window.
    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Fails with [`ModelError::Cancelled`] once cancelled.
    pub(super) fn check(&self) -> Result<(), ModelError> {
        if self.cancelled.load(Ordering::Acquire) {
            Err(ModelError::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancelled_flag_fails_every_check_on_every_clone() {
        let cancellation = Cancellation::default();
        let clone = cancellation.clone();
        assert!(clone.check().is_ok());
        cancellation.cancel();
        assert!(matches!(clone.check(), Err(ModelError::Cancelled)));
    }
}
