//! Reduces what the speech-context models observed into the labelled spans
//! of a [`Context`].

mod sounds;
mod spans;
mod speaker;

use std::fmt;

use super::{
    context::Context,
    observations::{SoundObservations, SpeakerWindow},
};

/// The stretch of a recording the models analysed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Audio {
    /// Where the analysed audio starts in the recording; observation times
    /// are relative to it and reported spans are offset by it.
    pub offset_ms: u64,
    /// The length of the analysed audio; sound spans are clipped to it.
    pub duration_ms: u64,
}

/// An observation the model owner should never produce.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ReductionError {
    /// The analysed audio has no duration.
    EmptyAudio,
    /// Speaker windows do not start in time order.
    SpeakerWindowsOutOfOrder,
    /// A speaker window does not end after it starts.
    SpeakerWindowWithoutDuration { window: usize },
    /// Sound frames do not start in time order.
    SoundFramesOutOfOrder,
    /// A sound frame does not end after it starts.
    SoundFrameWithoutDuration { frame: usize },
    /// A sound frame does not hold one score per catalogue class.
    ScoreVectorLength { frame: usize },
    /// A sound frame holds a score outside `0.0..=1.0`.
    ScoreOutOfRange { frame: usize },
}

impl fmt::Display for ReductionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyAudio => write!(formatter, "analysed audio has no duration"),
            Self::SpeakerWindowsOutOfOrder => {
                write!(formatter, "speaker windows must be time ordered")
            }
            Self::SpeakerWindowWithoutDuration { window } => {
                write!(
                    formatter,
                    "speaker window {window} must end after it starts"
                )
            }
            Self::SoundFrameWithoutDuration { frame } => {
                write!(formatter, "sound frame {frame} must end after it starts")
            }
            Self::SoundFramesOutOfOrder => write!(formatter, "sound frames must be time ordered"),
            Self::ScoreVectorLength { frame } => {
                write!(formatter, "sound frame {frame} must score every class")
            }
            Self::ScoreOutOfRange { frame } => {
                write!(
                    formatter,
                    "sound frame {frame} scores must be within 0 to 1"
                )
            }
        }
    }
}

impl std::error::Error for ReductionError {}

/// The speech context of `audio` from what each track observed; a track that
/// is `None` is reported unavailable, and the status follows from how many
/// are. Fails when an observation breaks its owner's contract.
pub(crate) fn reduce_speech_context(
    speaker: Option<&[SpeakerWindow]>,
    sounds: Option<&SoundObservations>,
    audio: Audio,
) -> Result<Context, ReductionError> {
    if audio.duration_ms == 0 {
        return Err(ReductionError::EmptyAudio);
    }
    let speaker = speaker
        .map(speaker::reduce)
        .transpose()?
        .map(|(emotions, vocal)| {
            (
                spans::shift(emotions, audio.offset_ms),
                spans::shift(vocal, audio.offset_ms),
            )
        });
    let sounds = sounds
        .map(|observations| sounds::reduce(observations, audio.duration_ms))
        .transpose()?
        .map(|sounds| spans::shift(sounds, audio.offset_ms));
    Ok(Context::from_tracks(speaker, sounds))
}

#[cfg(test)]
mod tests;
