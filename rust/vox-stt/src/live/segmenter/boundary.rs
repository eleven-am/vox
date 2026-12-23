//! Voice activity boundaries: speech onsets and resumptions, pause windows,
//! and rollovers of turns that outgrow the decode window.

use super::{Boundary, Segmenter, SegmenterEvent};
use crate::{
    live::{
        events::LiveEvent, MAX_ACTIVE_SAMPLES, MAX_SMART_PAUSE_SPAN, MAX_SMART_TURN_TAIL,
        MAX_TURN_TAIL, VAD_FRAME, VAD_PAUSE_SAMPLES,
    },
    stitch::OVERLAP_SAMPLES,
    Error, Result,
};

impl Segmenter {
    pub(super) fn vad_boundary(
        &mut self,
        detected: bool,
        cursor: u64,
        events: &mut Vec<SegmenterEvent>,
    ) -> Boundary {
        if !detected {
            self.active_samples = 0;
            return Boundary::Silence;
        }
        if self.speech_start.is_none() && self.mode.detect_boundaries() {
            self.speech_start = Some(cursor);
            self.last_partial_end = None;
            #[cfg(feature = "turn-replay")]
            if let Some(trace) = &self.mode.trace {
                trace.speech_onset(cursor);
            }
            if self.mode.conversation_events {
                events.push(SegmenterEvent::Notify(LiveEvent::SpeechStarted {
                    sample: cursor,
                }));
            }
        }
        if let Some(end) = self.pause_from.take() {
            self.active_pause = None;
            if let Some(endpoint) = &mut self.mode.endpoint {
                let pause_samples = cursor.saturating_sub(end);
                self.pause_history.observe_resumption(pause_samples);
                #[cfg(feature = "turn-replay")]
                endpoint.observe_resumption(
                    cursor,
                    cursor.saturating_sub(VAD_FRAME as u64).saturating_sub(end),
                );
                endpoint.resume();
            }
            events.push(SegmenterEvent::Resumed);
        }
        self.active_samples += VAD_FRAME;
        let smart_endpoint = self.mode.endpoint.is_some();
        let tail_full = self
            .tail_start
            .is_some_and(|start| tail_needs_rollover_for(start, cursor, smart_endpoint));
        let active_limit = if smart_endpoint {
            MAX_ACTIVE_SAMPLES - MAX_SMART_PAUSE_SPAN as usize
        } else {
            MAX_ACTIVE_SAMPLES
        };
        if tail_full || self.active_samples >= active_limit {
            self.detector.flush();
            self.active_samples = 0;
            Boundary::Window
        } else {
            Boundary::Silence
        }
    }

    pub(super) fn retain_paused_window(&mut self, cursor: u64, events: &mut Vec<SegmenterEvent>) {
        if self.mode.endpoint.is_some()
            && self.pause_from.is_some()
            && self
                .tail_start
                .is_some_and(|start| tail_needs_rollover_for(start, cursor, true))
        {
            self.tail_start = None;
            if self.pause_from != self.rollover_end {
                events.push(SegmenterEvent::RetainPaused);
            }
        }
    }

    pub(super) fn score_rollover_pause(
        &mut self,
        cursor: u64,
        events: &mut Vec<SegmenterEvent>,
    ) -> Result<()> {
        let Some(end) = self.rollover_end.filter(|_| self.rollover_pause_pending) else {
            return Ok(());
        };
        if self.detector.detected() {
            return Ok(());
        }
        if self.mode.endpoint.is_none() {
            self.rollover_pause_pending = false;
            self.pause_from = Some(end);
        } else if cursor.saturating_sub(end) >= VAD_PAUSE_SAMPLES {
            let start = end.saturating_sub(crate::smart_turn::AUDIO_LIMIT as u64);
            #[cfg(feature = "turn-replay")]
            let trace = self.mode.trace.as_ref().map(|trace| trace.begin_pause(end));
            self.start_pause_score(
                start,
                end,
                cursor,
                #[cfg(feature = "turn-replay")]
                trace,
            )?;
            self.rollover_pause_pending = false;
            self.pause_from = Some(end);
            self.stop_speech(end, events);
        }
        Ok(())
    }

    pub(super) fn drain(
        &mut self,
        events: &mut Vec<SegmenterEvent>,
        boundary: Boundary,
        cursor: u64,
        eof: bool,
    ) -> Result<()> {
        while let Some(segment) = self.detector.front() {
            self.detector.pop();
            let start = u64::try_from(segment.start())
                .map_err(|_| Error::Model("Silero produced a negative offset".into()))?
                + self.detector_offset;
            let end = (start + segment.n().max(0) as u64).min(cursor);
            if end <= start
                || self
                    .rollover_end
                    .is_some_and(|rollover_end| end <= rollover_end)
            {
                continue;
            }
            let start_sample = *self.tail_start.get_or_insert(start);
            if self.mode.endpoint.is_some() {
                self.speech_gaps.observe(start..end, start_sample);
                self.pause_history.observe_voice(start, end);
                #[cfg(feature = "turn-replay")]
                if let Some(trace) = &self.mode.trace {
                    trace.segment(start, end);
                }
            }
            let window = self.window(start_sample, end, cursor)?;
            if self.mode.capture_context {
                let head = cursor - self.audio.len() as u64;
                let range = (start_sample - head) as usize..(end - head) as usize;
                self.context
                    .append(start_sample, self.audio.range(range).copied());
            }
            match boundary {
                Boundary::Silence => {
                    let mut window = self.score_pause(window, eof, cursor)?;
                    if !eof && start_sample == start && self.rollover_end.is_none() {
                        window.speech_onset = self.speech_start;
                    }
                    self.stop_speech(end, events);
                    self.rollover_end = None;
                    self.rollover_pause_pending = false;
                    self.pause_from = Some(end);
                    events.push(SegmenterEvent::Candidate(window));
                }
                Boundary::Window => {
                    self.tail_start = Some(end.saturating_sub(OVERLAP_SAMPLES as u64));
                    self.rollover_end = Some(end);
                    self.rollover_pause_pending = true;
                    events.push(SegmenterEvent::Rollover(window));
                }
            }
        }
        Ok(())
    }
}

pub(super) fn tail_needs_rollover(start: u64, cursor: u64) -> bool {
    cursor.saturating_sub(start) >= MAX_TURN_TAIL
}

pub(super) fn tail_needs_rollover_for(start: u64, cursor: u64, smart: bool) -> bool {
    if smart {
        return cursor.saturating_sub(start) >= MAX_SMART_TURN_TAIL;
    }
    tail_needs_rollover(start, cursor)
}
