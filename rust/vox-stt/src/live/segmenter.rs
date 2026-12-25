//! Voice activity segmentation of a session's audio into turn windows.
//!
//! The segmenter runs Silero over 32 ms frames on the session's audio clock
//! and keeps the recent audio. It emits [`SegmenterEvent`]s: a candidate
//! window at each pause, a rollover when a turn outgrows the decode window,
//! and the end or commit of a turn. Boundary detection lives in `boundary`,
//! turn-end decisions in `pause`, and the side audio for evidence and
//! partial decodes in `scans`.

mod boundary;
mod pause;
mod scans;

use std::collections::VecDeque;

use sherpa_onnx::VoiceActivityDetector;

use super::{
    events::LiveEvent,
    evidence::{EvidenceCadence, EvidenceScan},
    mode::LiveMode,
    silence::SpeechGaps,
    window::{AudioWindow, PauseId},
    LIVE_AUDIO_CAPACITY, VAD_FRAME,
};
use crate::{context_audio, turn_endpoint::PauseHistory, Error, Result, MAX_WINDOW_SAMPLES};

const VAD_CONTEXT_SAMPLES: usize = 64;

/// What the segmenter observed in one packet, in audio order.
pub(super) enum SegmenterEvent {
    /// A pause began; this window holds the speech before it.
    Candidate(AudioWindow),
    /// Speech resumed in the current pause.
    Resumed,
    /// The turn outgrew the decode window; this window holds its head.
    Rollover(AudioWindow),
    /// A pause outlasted the decode window; its transcript is kept for the turn.
    RetainPaused,
    /// The turn ended after silence, or the input ended.
    Ended,
    /// The turn-end model committed the turn at its recognized pause.
    Committed,
    /// An event to publish unchanged.
    Notify(LiveEvent),
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Boundary {
    Silence,
    Window,
}

/// Silero detection state and the session's retained audio.
pub(super) struct Segmenter {
    detector: VoiceActivityDetector,
    pending: Vec<f32>,
    real_samples: u64,
    detector_offset: u64,
    active_samples: usize,
    audio: VecDeque<f32>,
    tail_start: Option<u64>,
    speech_gaps: SpeechGaps,
    pause_from: Option<u64>,
    rollover_end: Option<u64>,
    rollover_pause_pending: bool,
    pause_history: PauseHistory,
    speech_start: Option<u64>,
    active_pause: Option<PauseId>,
    last_pause: u64,
    evidence: EvidenceCadence,
    last_partial_end: Option<u64>,
    context: context_audio::Capture,
    mode: LiveMode,
}

impl Segmenter {
    pub(super) fn new(detector: VoiceActivityDetector, mode: LiveMode) -> Self {
        Self {
            detector,
            pending: Vec::new(),
            real_samples: 0,
            detector_offset: 0,
            active_samples: 0,
            audio: VecDeque::with_capacity(LIVE_AUDIO_CAPACITY),
            tail_start: None,
            speech_gaps: SpeechGaps::default(),
            pause_from: None,
            rollover_end: None,
            rollover_pause_pending: false,
            pause_history: PauseHistory::default(),
            speech_start: None,
            active_pause: None,
            last_pause: 0,
            evidence: EvidenceCadence::default(),
            last_partial_end: None,
            context: context_audio::Capture::default(),
            mode,
        }
    }

    pub(super) fn mode(&self) -> &LiveMode {
        &self.mode
    }

    /// The onset of the speech in progress, when boundaries are tracked.
    pub(super) fn speech_start(&self) -> Option<u64> {
        self.speech_start
    }

    /// The retained and pending samples of the session's recent audio.
    #[cfg(test)]
    pub(super) fn held_samples(&self) -> usize {
        self.audio.len() + self.pending.len()
    }

    /// Records that an evidence scan was dispatched.
    pub(super) fn record_evidence(&mut self, scan: EvidenceScan) {
        self.evidence.record(scan);
    }

    /// Forgets the current utterance: its audio, detector state and pause history.
    pub(super) fn discard_utterance(&mut self) {
        self.detector.reset();
        self.detector.clear();
        self.detector_offset = self.real_samples;
        self.pending.clear();
        self.audio.clear();
        self.active_samples = 0;
        self.tail_start = None;
        self.speech_gaps.reset();
        self.pause_from = None;
        self.rollover_end = None;
        self.rollover_pause_pending = false;
        self.pause_history = PauseHistory::default();
        self.speech_start = None;
        self.active_pause = None;
        self.evidence = EvidenceCadence::default();
        self.last_partial_end = None;
        self.context.finish();
        if let Some(endpoint) = &mut self.mode.endpoint {
            endpoint.resume();
        }
    }

    /// Segments `audio`, and at `end` flushes the detector and ends the turn.
    pub(super) fn accept(&mut self, audio: Vec<f32>, end: bool) -> Result<Vec<SegmenterEvent>> {
        self.real_samples += audio.len() as u64;
        let mut pending = std::mem::take(&mut self.pending);
        pending.extend(audio);
        let mut events = Vec::new();
        let next_frame_start = self.real_samples - pending.len() as u64;
        let (frames, _) = pending.as_chunks::<VAD_FRAME>();
        let processed = frames.len() * VAD_FRAME;
        for (index, frame) in frames.iter().enumerate() {
            let cursor = next_frame_start + ((index + 1) * VAD_FRAME) as u64;
            self.accept_frame(frame, cursor, &mut events)?;
        }
        pending.drain(..processed);
        if end {
            #[cfg(feature = "turn-replay")]
            if let (Some(endpoint), Some(pause_end)) = (&self.mode.endpoint, self.pause_from) {
                let decision_cursor = self.real_samples - pending.len() as u64;
                endpoint.observe_eof(self.real_samples, decision_cursor.saturating_sub(pause_end));
            }
            if let Some(endpoint) = &mut self.mode.endpoint {
                endpoint.resume();
            }
            self.retain_audio(&pending);
            pending.resize(VAD_FRAME, 0.0);
            self.detector.accept_waveform(&pending);
            self.detector.accept_waveform(&[0.0; VAD_CONTEXT_SAMPLES]);
            self.detector.flush();
            self.drain(&mut events, Boundary::Silence, self.real_samples, true)?;
            self.stop_speech(self.real_samples, &mut events);
            pending.clear();
            self.emit_context_audio(&mut events);
            events.push(SegmenterEvent::Ended);
        }
        self.pending = pending;
        Ok(events)
    }

    fn accept_frame(
        &mut self,
        frame: &[f32],
        cursor: u64,
        events: &mut Vec<SegmenterEvent>,
    ) -> Result<()> {
        self.retain_audio(frame);
        self.detector.accept_waveform(frame);
        self.retain_paused_window(cursor, events);
        let boundary = self.vad_boundary(self.detector.detected(), cursor, events);
        self.drain(events, boundary, cursor, false)?;
        self.score_rollover_pause(cursor, events)?;
        self.finish_silent_turn(cursor, None, events)?;
        Ok(())
    }

    fn retain_audio(&mut self, audio: &[f32]) {
        let excess = (self.audio.len() + audio.len()).saturating_sub(LIVE_AUDIO_CAPACITY);
        self.audio.drain(..excess);
        self.audio.extend(audio.iter().copied());
    }

    fn stop_speech(&mut self, sample: u64, events: &mut Vec<SegmenterEvent>) {
        if self.speech_start.take().is_some() && self.mode.conversation_events {
            events.push(SegmenterEvent::Notify(LiveEvent::SpeechStopped { sample }));
        }
    }

    fn emit_context_audio(&mut self, events: &mut Vec<SegmenterEvent>) {
        if let Some(audio) = self.context.finish() {
            events.push(SegmenterEvent::Notify(LiveEvent::ContextAudio(audio)));
        }
    }

    fn window(&self, start_sample: u64, end_sample: u64, cursor: u64) -> Result<AudioWindow> {
        let head = cursor - self.audio.len() as u64;
        if start_sample < head
            || end_sample <= start_sample
            || end_sample > cursor
            || end_sample - start_sample > MAX_WINDOW_SAMPLES as u64
        {
            return Err(Error::Model("Silero exceeded the live window bound".into()));
        }
        let audio = self
            .speech_gaps
            .prepare(&self.audio, head, start_sample..end_sample);
        Ok(AudioWindow {
            start_sample,
            end_sample,
            audio,
            pause: None,
            speech_onset: None,
            #[cfg(feature = "turn-replay")]
            trace: None,
        })
    }
}

#[cfg(test)]
#[path = "segmenter_tests.rs"]
mod tests;
