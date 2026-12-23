//! The utterance being published: its pending or recognized pause window,
//! the windows already stitched across long pauses, and its turn preview.
//! Publishing its transcripts lives in [`publish`].

use tokio::sync::mpsc;

use super::{
    decoded::RecognizedWindow,
    decoder::LiveDecoder,
    events::{emit, LiveEvent},
    mode::LiveMode,
    segmenter::Segmenter,
    window::{AudioWindow, PauseId, PreviewDraft, RecognizedPause},
};
#[cfg(feature = "turn-replay")]
use crate::turn_replay::Trace;
use crate::Result;

mod publish;
mod stitched;

use stitched::StitchedTurn;

/// Publication state of the current utterance.
///
/// A pause window is decoded early but published only when the segmenter
/// ends or commits the turn; speech resuming in the pause discards it.
#[derive(Default)]
pub(super) struct LiveTurn {
    candidate: Option<Candidate>,
    stitched: Option<StitchedTurn>,
    offered_preview: Option<PauseId>,
    word_timestamps: bool,
    #[cfg(feature = "turn-replay")]
    trace: Option<Trace>,
}

enum Candidate {
    Pending(AudioWindow),
    Recognized(RecognizedWindow),
}

impl LiveTurn {
    /// An empty turn configured by the session `mode`.
    pub(super) fn new(mode: &LiveMode) -> Self {
        Self {
            word_timestamps: mode.word_timestamps,
            #[cfg(feature = "turn-replay")]
            trace: mode.trace.clone(),
            ..Self::default()
        }
    }

    /// Drops the utterance's unpublished windows and reports the discard.
    pub(super) async fn discard_utterance(
        &mut self,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        self.candidate = None;
        self.stitched = None;
        self.offered_preview = None;
        emit(transcripts, LiveEvent::UtteranceDiscarded).await
    }

    /// The pause whose window is recognized and awaiting publication, or the
    /// end of the stitched utterance.
    pub(super) fn recognized_pause(&self) -> Option<RecognizedPause> {
        if let Some(Candidate::Recognized(window)) = &self.candidate {
            return Some(RecognizedPause {
                pause: window.pause,
                end_sample: window.end_sample,
            });
        }
        self.stitched.as_ref().map(|stitched| RecognizedPause {
            pause: None,
            end_sample: stitched.end_sample(),
        })
    }

    /// Makes `window` the utterance's pending window, cancelling any decode
    /// requested for the previous one.
    pub(super) fn set_candidate(&mut self, window: AudioWindow, decoder: &mut LiveDecoder) {
        decoder.cancel_request();
        self.candidate = Some(Candidate::Pending(window));
    }

    /// Starts decoding the pending window unless a decode is running.
    pub(super) fn start_candidate(&mut self, decoder: &mut LiveDecoder) {
        if decoder.is_running() {
            return;
        }
        if let Some(Candidate::Pending(window)) = self
            .candidate
            .take_if(|candidate| matches!(candidate, Candidate::Pending(_)))
        {
            decoder.start(window);
        }
    }

    /// Holds `window` until the turn ends, commits or resumes.
    pub(super) fn accept_decode(&mut self, window: RecognizedWindow) {
        self.candidate = Some(Candidate::Recognized(window));
    }

    /// Drops the pause window because speech resumed in the pause.
    pub(super) fn resume(&mut self, decoder: &mut LiveDecoder) {
        self.candidate = None;
        self.offered_preview = None;
        decoder.cancel_final_request();
    }

    /// Offers a preview of the recognized pause window if the segmenter has
    /// one for it.
    pub(super) fn preview_open_pause(
        &mut self,
        segmenter: &Segmenter,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) {
        let Some(Candidate::Recognized(window)) = &self.candidate else {
            return;
        };
        if let Some(preview) = segmenter.preview(window) {
            self.offer_preview(preview, transcripts);
        }
    }

    /// Sends `preview` unless the utterance is stitched, the preview was
    /// already offered, or the event queue is full.
    pub(super) fn offer_preview(
        &mut self,
        preview: PreviewDraft,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) {
        let PreviewDraft { id, segment } = preview;
        if self.stitched.is_none()
            && self.offered_preview != Some(id)
            && transcripts
                .try_send(LiveEvent::TurnPreview { id: id.0, segment })
                .is_ok()
        {
            self.offered_preview = Some(id);
            #[cfg(feature = "turn-replay")]
            if let Some(trace) = &self.trace {
                trace.preview();
            }
        }
    }
}

#[cfg(test)]
#[path = "turn_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "turn_pause_tests.rs"]
mod pause_tests;
