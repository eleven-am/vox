use super::track;
use crate::speech_context::model_error::ModelError;

#[test]
fn a_cancelled_track_stays_cancelled() {
    assert!(matches!(
        track::<u8>("speaker", Err(ModelError::Cancelled)),
        Err(ModelError::Cancelled)
    ));
}

#[test]
fn a_failed_track_is_unavailable() {
    assert!(matches!(
        track::<u8>("sounds", Err(ModelError::Engine("sounds"))),
        Ok(None)
    ));
}

#[test]
fn a_successful_track_is_kept() {
    assert!(matches!(track("sounds", Ok(7)), Ok(Some(7))));
}
