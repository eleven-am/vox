//! Live speech recognition: a session turns a stream of PCM or encoded audio
//! packets into transcripts, partials, turn previews and conversation events.
//!
//! A session runs one worker task. The worker normalizes each packet
//! (`audio`), runs Silero voice activity detection over it (`segmenter`),
//! decodes the windows the segmenter releases on the shared GPU scheduler
//! (`decoder`), and stitches recognized windows into published utterances
//! (`turn`).

mod audio;
mod decoded;
mod decoder;
mod events;
mod evidence;
mod io;
mod mode;
#[cfg(feature = "turn-replay")]
mod replay;
mod segmenter;
mod session;
mod silence;
mod silero;
#[cfg(test)]
mod test_support;
mod turn;
mod window;
mod worker;

use crate::{stitch::OVERLAP_SAMPLES, MAX_WINDOW_SAMPLES, SAMPLE_RATE};

pub use events::{EvidenceControl, EvidenceRequest, EvidenceSource, LiveEvent};
pub use io::{LiveInput, LiveOutput};
#[cfg(feature = "turn-replay")]
pub use replay::collect_turn_audio;
pub use session::{LiveFormat, LiveSession};
pub(crate) use silero::Silero;
#[cfg(test)]
pub(crate) use test_support::silero as test_silero;

const VAD_FRAME: usize = Silero::FRAME_SAMPLES;
const VAD_PAUSE_MS: u64 = 400;
const VAD_PAUSE_SAMPLES: u64 = SAMPLE_RATE as u64 * VAD_PAUSE_MS / 1_000;
const TURN_SILENCE_SAMPLES: u64 = SAMPLE_RATE as u64 * crate::DEFAULT_LIVE_SILENCE_MS as u64 / 1000;
const MIN_SPEECH_SECONDS: f32 = 0.096;
const ONSET_LOOKAHEAD_SAMPLES: u64 = 5 * VAD_FRAME as u64;
const MAX_SMART_PAUSE_SPAN: u64 = VAD_PAUSE_SAMPLES + ONSET_LOOKAHEAD_SAMPLES;
const VAD_LOOKBACK: usize = 4 * VAD_FRAME + (SAMPLE_RATE as f32 * MIN_SPEECH_SECONDS) as usize;
const MAX_ACTIVE_SAMPLES: usize = MAX_WINDOW_SAMPLES - VAD_LOOKBACK - OVERLAP_SAMPLES;
const MAX_TURN_TAIL: u64 =
    (MAX_WINDOW_SAMPLES - VAD_LOOKBACK) as u64 - TURN_SILENCE_SAMPLES - ONSET_LOOKAHEAD_SAMPLES;
const MAX_SMART_TURN_TAIL: u64 = (MAX_WINDOW_SAMPLES - VAD_LOOKBACK) as u64 - MAX_SMART_PAUSE_SPAN;
const LIVE_AUDIO_CAPACITY: usize = MAX_WINDOW_SAMPLES + VAD_LOOKBACK;
