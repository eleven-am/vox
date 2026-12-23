//! RTC audio: 48 kHz mono Opus between the browser and the conversation.

mod playout;
mod transport;

pub(super) use self::{
    playout::Playout,
    transport::{receive_audio, send_audio},
};

/// The sample rate of RTC audio in both directions.
pub(super) const RATE: u32 = 48_000;
const FRAME: usize = 960;
