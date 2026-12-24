//! Observing what a call does while the user speaks over an assistant reply.

use crate::conversation_stream::next_reply;
use crate::live_grpc::audio_clock::{audio_time, ms, TAIL};
use crate::live_grpc::call::{play, Commands, Replies};
use crate::live_grpc::control_speech::first_audible_frame;
use crate::live_grpc::turn_events::{received_final, ReceivedFinal};
use crate::transcript_text::words;
use serde_json::json;
use std::time::Duration;
use tokio::time::Instant;
use vox::grpc::wire::converse_server_message::Msg as Reply;
use vox_stt::SAMPLE_RATE;

#[derive(Default)]
pub(crate) struct Overlap {
    pub(crate) suspend: Option<Instant>,
    pub(crate) suspends: usize,
    pub(crate) clear: Option<Instant>,
    pub(crate) confirmation: Option<(Instant, String)>,
    pub(crate) resumes: usize,
    pub(crate) speech_starts: usize,
    pub(crate) resumes_at_second_onset: Option<usize>,
    pub(crate) longest_resumed_hold: Option<Duration>,
    pub(crate) speech_boundaries: Vec<SpeechBoundary>,
    pub(crate) resume_times: Vec<Instant>,
    pub(crate) stale_frames: usize,
    pub(crate) audio_during_hold: usize,
    pub(crate) reply_frames: usize,
    pub(crate) wrong_clear_reason: bool,
    pub(crate) played_after_resume: bool,
    pub(crate) finals: Vec<ReceivedFinal>,
    pub(crate) start: Option<Instant>,
}

pub(crate) struct SpeechBoundary {
    pub(crate) kind: &'static str,
    pub(crate) timestamp_ms: u32,
    pub(crate) received_at: Instant,
}

impl Overlap {
    pub(crate) fn cleared_cleanly(&self) -> bool {
        self.clear
            .zip(self.suspend)
            .is_some_and(|(clear, suspend)| suspend <= clear)
            && self.stale_frames == 0
            && self.audio_during_hold == 0
            && !self.wrong_clear_reason
    }

    pub(crate) fn has_correct_final(&self, expected: &str, input_samples: usize) -> bool {
        let Some((start, clear)) = self.start.zip(self.clear) else {
            return false;
        };
        matches!(self.finals.as_slice(), [event]
            if event.at >= clear
                && event.at >= start + audio_time(input_samples)
                && words(&event.text) == words(expected))
    }
}

#[test]
fn barge_in_requires_the_only_correct_final_after_input_and_clear() {
    let start = Instant::now();
    let input_samples = SAMPLE_RATE as usize;
    let input_end = start + audio_time(input_samples);
    let clear = input_end + Duration::from_millis(100);
    let mut observation = Overlap {
        start: Some(start),
        clear: Some(start),
        finals: vec![ReceivedFinal {
            at: input_end - Duration::from_millis(1),
            end_sample: input_samples,
            text: "Wait, please.".into(),
            eou_probability: None,
            preview_id: None,
        }],
        ..Default::default()
    };
    assert!(!observation.has_correct_final("Wait, please.", input_samples));
    observation.clear = Some(clear);
    observation.finals[0].at = input_end;
    assert!(!observation.has_correct_final("Wait, please.", input_samples));
    observation.finals[0].at = clear;
    assert!(observation.has_correct_final("Wait, please.", input_samples));
}

pub(crate) async fn observe_overlap(
    commands: &Commands,
    replies: &mut Replies,
    response: &str,
    pcm: &[i16],
) -> Overlap {
    let start = Instant::now();
    let end = start + audio_time(pcm.len() + TAIL);
    let listen = async {
        let mut result = Overlap {
            start: Some(start),
            ..Default::default()
        };
        let mut held_by = None;
        while let Ok(event) = tokio::time::timeout_at(end, next_reply(replies)).await {
            let now = Instant::now();
            match event {
                Reply::SpeechStarted(event) => {
                    result.speech_starts += 1;
                    if result.speech_starts == 2 {
                        result.resumes_at_second_onset = Some(result.resumes);
                    }
                    result.speech_boundaries.push(SpeechBoundary {
                        kind: "started",
                        timestamp_ms: event.timestamp_ms,
                        received_at: now,
                    });
                }
                Reply::SpeechStopped(event) => result.speech_boundaries.push(SpeechBoundary {
                    kind: "stopped",
                    timestamp_ms: event.timestamp_ms,
                    received_at: now,
                }),
                Reply::InterruptionDetected(event) if event.response_id == response => {
                    result.confirmation = Some((now, event.partial_transcript));
                }
                Reply::AudioSuspend(event) if event.response_id == response => {
                    result.suspend.get_or_insert(now);
                    result.suspends += 1;
                    held_by = Some((event.candidate_id, now));
                }
                Reply::AudioClear(event) if event.response_id == response => {
                    result.clear.get_or_insert(now);
                    result.wrong_clear_reason |= event.reason != "interrupted";
                    held_by = None;
                }
                Reply::AudioResume(event) if event.response_id == response => {
                    if let Some((_, since)) = held_by.take_if(|(id, _)| *id == event.candidate_id) {
                        let elapsed = now.duration_since(since);
                        result.longest_resumed_hold =
                            result.longest_resumed_hold.max(Some(elapsed));
                        result.resumes += 1;
                        result.resume_times.push(now);
                    }
                }
                Reply::AudioDelta(event) if event.response_id == response => {
                    result.reply_frames += 1;
                    if result.clear.is_some() {
                        result.stale_frames += 1;
                    } else if held_by.is_some() {
                        result.audio_during_hold += 1;
                    } else if result.resumes > 0 {
                        result.played_after_resume = true;
                    }
                }
                Reply::TranscriptDone(event) => result.finals.push(received_final(event)),
                _ => (),
            }
        }
        result
    };
    tokio::join!(play(commands, start, pcm, TAIL), listen).1
}

pub(crate) fn report_overlap(
    kind: &str,
    id: &str,
    pcm: &[i16],
    expected: Option<&str>,
    observation: &Overlap,
) {
    let start = observation.start.unwrap();
    let first = first_audible_frame(pcm);
    let last = start + audio_time(pcm.len());
    let correct = observation.finals.iter().find(|event| {
        expected.is_some_and(|reference| words(&event.text) == words(reference)) && event.at >= last
    });
    let since_onset =
        |instant: Instant| ms(instant.saturating_duration_since(start + audio_time(first)));
    let confirmation = observation.confirmation.as_ref().map(
        |(at, text)| json!({"onset_to_confirmation_ms": since_onset(*at), "transcript": text}),
    );
    let speech_boundaries: Vec<_> = observation
        .speech_boundaries
        .iter()
        .map(|boundary| {
            json!({"kind": boundary.kind, "stream_ms": boundary.timestamp_ms,
                "received_ms": ms(boundary.received_at.duration_since(start))})
        })
        .collect();
    let resume_times: Vec<_> = observation
        .resume_times
        .iter()
        .map(|at| ms(at.duration_since(start)))
        .collect();
    println!(
        "VOX_LIVE_GRPC {}",
        json!({
            "kind":"overlap", "case":kind, "id":id, "suspend_ms":observation.suspend.map(since_onset),
            "clear_ms":observation.clear.map(since_onset), "resumes":observation.resumes,
            "speech_starts":observation.speech_starts, "suspends":observation.suspends,
            "resumes_at_second_onset":observation.resumes_at_second_onset,
            "speech_boundaries":speech_boundaries, "resume_received_ms":resume_times,
            "confirmation":confirmation,
            "audio_after_resume":observation.played_after_resume,
            "longest_resumed_hold_ms":observation.longest_resumed_hold.map(ms),
            "audio_during_hold":observation.audio_during_hold,
            "reply_frames":observation.reply_frames,
            "stale_audio_frames":observation.stale_frames, "wrong_clear_reason":observation.wrong_clear_reason,
                "input_end_to_first_exact_event_ms":correct.map(|event| ms(event.at.duration_since(last))),
            "finals":observation.finals.iter().map(|event| &event.text).collect::<Vec<_>>(),
        })
    );
}
