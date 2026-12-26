//! Fixtures shared by the live session's tests.

use std::{path::Path, sync::Arc};

use tokio::sync::{mpsc, Semaphore};

use super::{
    events::LiveEvent, mode::LiveMode, segmenter::Segmenter, silence::DecodeAudio, silero::Silero,
    window::AudioWindow,
};
use crate::{parakeet::Recognition, scheduler::Scheduler, Limits, Result, TranscriptSegment};

pub(super) fn segmenter(mode: LiveMode) -> Segmenter {
    silero().segmenter(mode).unwrap()
}

pub(super) fn silero() -> Silero {
    let model = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../src/vox/streaming/assets/silero_vad.onnx");
    Silero::load(&model).unwrap()
}

pub(super) fn gated_recording_of_decodes() -> (
    Arc<Scheduler>,
    Arc<Semaphore>,
    mpsc::UnboundedReceiver<usize>,
) {
    let gate = Arc::new(Semaphore::new(0));
    let (entered, windows) = mpsc::unbounded_channel();
    let decoder_gate = gate.clone();
    let scheduler = Scheduler::start_on(
        vox_runtime::Gpu::start().unwrap(),
        Limits::default(),
        move |audio| {
            let decoder_gate = decoder_gate.clone();
            let entered = entered.clone();
            async move {
                entered.send(audio.len()).unwrap();
                decoder_gate.acquire().await.unwrap().forget();
                recognized_length(&audio)
            }
        },
    );
    (scheduler, gate, windows)
}

pub(super) fn audio_window(samples: usize) -> AudioWindow {
    AudioWindow {
        start_sample: 200,
        end_sample: 200 + samples as u64,
        audio: DecodeAudio::unchanged(vec![0.1; samples]),
        pause: None,
        speech_onset: None,
        #[cfg(feature = "turn-replay")]
        trace: None,
    }
}

pub(super) fn recognized_length(audio: &[f32]) -> Result<Recognition> {
    Ok(Recognition {
        text: audio.len().to_string(),
        tokens: Vec::new(),
        offsets: Vec::new(),
        durations: Vec::new(),
    })
}

pub(super) fn assert_final(events: &mut mpsc::Receiver<LiveEvent>, samples: u64) {
    let end_sample = 200 + samples;
    assert_eq!(
        events.try_recv().unwrap(),
        LiveEvent::Transcript(TranscriptSegment {
            text: samples.to_string(),
            start_sample: 200,
            end_sample,
            words: Vec::new(),
        })
    );
    assert_eq!(
        events.try_recv().unwrap(),
        LiveEvent::UtteranceCompleted { end_sample }
    );
    assert!(events.try_recv().is_err());
}
