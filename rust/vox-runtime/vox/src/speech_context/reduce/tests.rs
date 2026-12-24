use serde_json::Value;

use super::{reduce_speech_context, Audio, ReductionError};
use crate::{
    grpc::struct_json,
    speech_context::{
        context::Context,
        observations::{SoundClass, SoundFrame, SoundObservations, SpeakerWindow},
    },
};

fn window(start_ms: u64, end_ms: u64, emotion: &str, event: &str) -> SpeakerWindow {
    SpeakerWindow {
        start_ms,
        end_ms,
        emotion: emotion.into(),
        event: event.into(),
    }
}

fn class(id: &str, label: &str, ancestors: &[&str]) -> SoundClass {
    SoundClass {
        id: id.into(),
        label: label.into(),
        ancestor_ids: ancestors.iter().map(|id| (*id).into()).collect(),
    }
}

fn frame(start_ms: u64, scores: &[f32]) -> SoundFrame {
    SoundFrame {
        start_ms,
        end_ms: start_ms + 960,
        scores: scores.to_vec(),
    }
}

fn sounds(classes: Vec<SoundClass>, frames: Vec<SoundFrame>) -> SoundObservations {
    SoundObservations { classes, frames }
}

fn audio(duration_ms: u64) -> Audio {
    Audio {
        offset_ms: 0,
        duration_ms,
    }
}

fn wire(context: Context) -> Value {
    struct_json(context.into_wire())
}

fn reduced_speaker(windows: &[SpeakerWindow]) -> Result<Value, ReductionError> {
    let context = reduce_speech_context(Some(windows), None, audio(60_000))?;
    Ok(wire(context))
}

fn reduced_sounds(
    observations: &SoundObservations,
    duration_ms: u64,
) -> Result<Value, ReductionError> {
    let context = reduce_speech_context(None, Some(observations), audio(duration_ms))?;
    Ok(wire(context)["sounds"].clone())
}

mod context;
mod sounds;
mod speaker;
