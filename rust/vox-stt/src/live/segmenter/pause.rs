//! Turn-end decisions at a pause: scoring it with the smart-turn model, and
//! ending or committing the turn once the pause is long or complete enough.

#[cfg(feature = "turn-replay")]
use crate::turn_replay::PauseTrace;
use crate::{
    live::{
        events::LiveEvent,
        window::{AudioWindow, PauseId, RecognizedPause},
        ONSET_LOOKAHEAD_SAMPLES, TURN_SILENCE_SAMPLES,
    },
    turn_endpoint::{score_audio_span, PauseHistory},
    Result,
};

use super::{Segmenter, SegmenterEvent};

impl Segmenter {
    /// Ends or commits the turn at the open pause when it is long or complete enough.
    ///
    /// `recognized` is the transcript the turn already holds; the smart-turn
    /// endpoint commits only a pause whose transcript is ready.
    pub(super) fn finish_silent_turn(
        &mut self,
        cursor: u64,
        recognized: Option<RecognizedPause>,
        events: &mut Vec<SegmenterEvent>,
    ) -> Result<()> {
        let Some(end) = self.pause_from else {
            return Ok(());
        };
        let can_release = !self.mode.collecting()
            && recognized.is_some_and(|ready| {
                ready.matches(self.active_pause, end, self.tail_start.is_none())
            });
        let terminal = if let Some(endpoint) = &mut self.mode.endpoint {
            let Some(verdict) = endpoint.poll(
                &self.pause_history,
                cursor.saturating_sub(end),
                can_release,
                #[cfg(feature = "turn-replay")]
                cursor,
            )?
            else {
                return Ok(());
            };
            if self.mode.conversation_events {
                events.push(SegmenterEvent::Notify(LiveEvent::EndpointScored {
                    probability: verdict.probability,
                    end_sample: end,
                    complete: verdict.release,
                }));
            }
            if !verdict.release {
                return Ok(());
            }
            #[cfg(feature = "turn-replay")]
            endpoint.observe_commit(cursor);
            endpoint.resume();
            SegmenterEvent::Committed
        } else if confirmed_silence(end, cursor) < TURN_SILENCE_SAMPLES {
            return Ok(());
        } else {
            SegmenterEvent::Ended
        };
        self.tail_start = None;
        self.speech_gaps.reset();
        self.pause_from = None;
        self.active_pause = None;
        self.rollover_end = None;
        self.rollover_pause_pending = false;
        self.pause_history = PauseHistory::default();
        self.stop_speech(end, events);
        self.emit_context_audio(events);
        events.push(terminal);
        Ok(())
    }

    /// Gives the endpoint a chance to commit once a packet is fully processed.
    pub(in crate::live) fn release_after_packet(
        &mut self,
        backlog_drained: bool,
        recognized: Option<RecognizedPause>,
        events: &mut Vec<SegmenterEvent>,
    ) -> Result<()> {
        if self.mode.endpoint.is_some() {
            let Some(ready) = release_candidate(backlog_drained, recognized, events) else {
                return Ok(());
            };
            let cursor = self.real_samples - self.pending.len() as u64;
            self.finish_silent_turn(cursor, Some(ready), events)?;
        }
        Ok(())
    }

    pub(super) fn score_pause(
        &mut self,
        window: AudioWindow,
        eof: bool,
        cursor: u64,
    ) -> Result<AudioWindow> {
        let mut window = window;
        if !eof && self.mode.endpoint.is_some() {
            self.last_pause += 1;
            let id = PauseId(self.last_pause);
            self.active_pause = Some(id);
            window.pause = Some(id);
            #[cfg(feature = "turn-replay")]
            {
                window.trace = self
                    .mode
                    .trace
                    .as_ref()
                    .map(|trace| trace.begin_pause(window.end_sample));
            }
            self.start_pause_score(
                window.start_sample,
                window.end_sample,
                cursor,
                #[cfg(feature = "turn-replay")]
                window.trace.clone(),
            )?;
        }
        Ok(window)
    }

    pub(super) fn start_pause_score(
        &mut self,
        start: u64,
        end: u64,
        cursor: u64,
        #[cfg(feature = "turn-replay")] trace: Option<PauseTrace>,
    ) -> Result<()> {
        let Some(endpoint) = &mut self.mode.endpoint else {
            return Ok(());
        };
        let head = cursor - self.audio.len() as u64;
        let span = score_audio_span(start.max(head), end, cursor);
        let indices = (span.start - head) as usize..(span.end - head) as usize;
        let snapshot = self.audio.range(indices).copied().collect();
        #[cfg(feature = "turn-replay")]
        if let Some(trace) = &trace {
            self.pause_history.trace(trace);
        }
        endpoint.start(
            snapshot,
            #[cfg(feature = "turn-replay")]
            trace,
            #[cfg(feature = "turn-replay")]
            cursor,
            #[cfg(feature = "turn-replay")]
            cursor.saturating_sub(end),
        )
    }
}

/// The transcript that may commit the turn after this packet, if any.
///
/// None while more packets are queued or when speech resumed in this packet.
pub(super) fn release_candidate(
    backlog_drained: bool,
    recognized: Option<RecognizedPause>,
    packet_events: &[SegmenterEvent],
) -> Option<RecognizedPause> {
    if !backlog_drained {
        return None;
    }
    if packet_events
        .iter()
        .any(|event| matches!(event, SegmenterEvent::Resumed))
    {
        return None;
    }
    recognized
}

pub(super) fn confirmed_silence(speech_end: u64, cursor: u64) -> u64 {
    cursor
        .saturating_sub(speech_end)
        .saturating_sub(ONSET_LOOKAHEAD_SAMPLES)
}
