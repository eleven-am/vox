use std::path::Path;

use super::{
    boundary::{tail_needs_rollover, tail_needs_rollover_for},
    pause::{confirmed_silence, release_candidate},
    *,
};
use crate::{
    live::{
        silero::Silero,
        window::{PauseId, RecognizedPause},
        MAX_SMART_PAUSE_SPAN, MAX_SMART_TURN_TAIL, MAX_TURN_TAIL, ONSET_LOOKAHEAD_SAMPLES,
        TURN_SILENCE_SAMPLES, VAD_PAUSE_SAMPLES,
    },
    PartialCadence, SAMPLE_RATE,
};

fn segmenter() -> Segmenter {
    let model = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../src/vox/streaming/assets/silero_vad.onnx");
    Silero::load(&model)
        .unwrap()
        .segmenter(LiveMode::default())
        .unwrap()
}

#[test]
fn pause_uses_audio_clock_and_leaves_room_to_detect_resumption_at_each_boundary() {
    let end = SAMPLE_RATE as u64;
    for boundary in [TURN_SILENCE_SAMPLES, VAD_PAUSE_SAMPLES] {
        assert!(confirmed_silence(end, end + boundary) < boundary);
        assert_eq!(
            confirmed_silence(end, end + boundary + ONSET_LOOKAHEAD_SAMPLES),
            boundary
        );
    }
}

#[test]
fn rolling_window_keeps_space_for_a_late_pause_and_its_resumption() {
    let start = 1_000;
    let cursor = start + MAX_TURN_TAIL;
    assert!(!tail_needs_rollover(start, cursor - 1));
    assert!(tail_needs_rollover(start, cursor));
    assert!(
        cursor + TURN_SILENCE_SAMPLES + ONSET_LOOKAHEAD_SAMPLES + VAD_FRAME as u64
            <= start + MAX_WINDOW_SAMPLES as u64
    );
    let smart_cursor = start + MAX_SMART_TURN_TAIL;
    assert!(!tail_needs_rollover_for(start, smart_cursor - 1, true));
    assert!(tail_needs_rollover_for(start, smart_cursor, true));
    assert!(
        smart_cursor + MAX_SMART_PAUSE_SPAN + VAD_FRAME as u64 <= start + MAX_WINDOW_SAMPLES as u64
    );
}

#[test]
fn a_rollover_close_to_the_last_word_survives_the_vad_hangover() {
    let mut segmenter = segmenter();
    let end = VAD_FRAME as u64;
    segmenter.real_samples = end;
    segmenter.tail_start = Some(0);
    segmenter.rollover_end = Some(end);
    segmenter.rollover_pause_pending = true;
    let mut events = Vec::new();
    for frame in 1..=4 {
        let cursor = end + frame * VAD_FRAME as u64;
        assert!(matches!(
            segmenter.vad_boundary(true, cursor, &mut events),
            Boundary::Silence
        ));
        assert!(events.is_empty());
    }
    let silence = (TURN_SILENCE_SAMPLES + ONSET_LOOKAHEAD_SAMPLES) as usize;
    let events = segmenter.accept(vec![0.0; silence], false).unwrap();
    assert!(matches!(events.as_slice(), [SegmenterEvent::Ended]));
    assert_eq!(segmenter.tail_start, None);
    assert_eq!(segmenter.rollover_end, None);
}

#[test]
fn a_new_utterance_cannot_inherit_the_previous_partial_stride() {
    let mut segmenter = segmenter();
    let cadence = PartialCadence::from_milliseconds(250, 1_000).unwrap();
    segmenter.mode.conversation_events = true;
    segmenter.mode.partials = Some(cadence);
    let mut events = Vec::new();
    let second_onset = 10_000;
    segmenter.last_partial_end = Some(8_000);
    segmenter.vad_boundary(true, second_onset, &mut events);
    segmenter.real_samples = second_onset + cadence.stride_samples - 1;
    segmenter.retain_audio(&vec![0.1; cadence.stride_samples as usize - 1]);
    assert!(segmenter.partial_audio().is_none());
    segmenter.real_samples += 1;
    segmenter.retain_audio(&[0.1]);
    let (partial, audio) = segmenter.partial_audio().unwrap();
    assert_eq!(partial.speech_start, second_onset);
    assert_eq!(partial.end_sample, segmenter.real_samples);
    assert_eq!(audio.len(), 8_800);
}

#[test]
fn a_ready_transcript_must_belong_to_the_current_pause() {
    let recognized = RecognizedPause {
        pause: Some(PauseId(3)),
        end_sample: 8_000,
    };
    assert!(recognized.matches(Some(PauseId(3)), 8_000, false));
    assert!(!recognized.matches(Some(PauseId(4)), 8_000, true));
    assert!(!recognized.matches(Some(PauseId(3)), 16_000, false));
    let retained = RecognizedPause {
        pause: None,
        end_sample: recognized.end_sample,
    };
    assert!(!retained.matches(Some(PauseId(3)), 8_000, false));
    assert!(retained.matches(Some(PauseId(3)), 8_000, true));
    assert!(retained.matches(None, 8_000, false));
}

#[test]
fn a_ready_transcript_cannot_commit_a_pause_when_accepted_audio_resumes_speech() {
    let recognized = Some(RecognizedPause {
        pause: Some(PauseId(3)),
        end_sample: 8_000,
    });
    let mut events = vec![SegmenterEvent::Notify(LiveEvent::EndpointScored {
        probability: 0.1,
        end_sample: 8_000,
        complete: false,
    })];
    assert!(release_candidate(true, recognized, &events).is_some());
    assert!(release_candidate(false, recognized, &events).is_none());
    events.push(SegmenterEvent::Resumed);
    assert!(release_candidate(true, recognized, &events).is_none());
}
