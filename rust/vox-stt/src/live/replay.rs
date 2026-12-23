//! Offline collection of a recording's turn decisions for the replay benchmark.

use std::path::Path;

use tokio::runtime::Handle;

use super::{mode::LiveMode, session::LiveFormat, silero::Silero, VAD_FRAME};
use crate::{
    turn_endpoint::TurnEndpoint,
    turn_replay::{Observation, Trace},
    Error, Result, SmartTurn, SAMPLE_RATE,
};

/// Runs 16 kHz mono `samples` through segmentation and turn scoring without
/// recognition, and returns every pause the endpoint observed.
///
/// Must be called outside a Tokio runtime; fails with
/// [`Error::Configuration`] inside one and with [`Error::Model`] when Silero
/// or the smart-turn model fails.
pub fn collect_turn_audio(
    silero_path: &Path,
    model: SmartTurn,
    samples: &[i16],
) -> Result<Observation> {
    if Handle::try_current().is_ok() {
        return Err(Error::Configuration(
            "synchronous replay must run outside Tokio",
        ));
    }
    let trace = Trace::new();
    let mut segmenter = Silero::load(silero_path)?.segmenter(LiveMode {
        endpoint: Some(TurnEndpoint::for_collection(model)),
        collect: true,
        trace: Some(trace.clone()),
        ..LiveMode::default()
    })?;
    let mut audio = LiveFormat {
        sample_rate: SAMPLE_RATE,
        channels: 1,
    }
    .normalizer()?;
    for frame in samples.chunks(VAD_FRAME) {
        segmenter.accept(audio.normalize(frame, false), false)?;
    }
    segmenter.accept(audio.normalize(&[], true), true)?;
    trace.finish()
}
