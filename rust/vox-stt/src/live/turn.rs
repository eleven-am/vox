//! The utterance being published: its pending or recognized pause window,
//! the windows already stitched across long pauses, and its turn preview.

use tokio::sync::mpsc;

use super::{
    decoded::{Decoded, RecognizedWindow},
    decoder::LiveDecoder,
    events::{emit, LiveEvent},
    mode::LiveMode,
    segmenter::Segmenter,
    window::{AudioWindow, PauseId, PreviewDraft, RecognizedPause},
};
#[cfg(feature = "turn-replay")]
use crate::turn_replay::Trace;
use crate::{
    stitch::{Stitcher, Window},
    Error, Result,
};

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

struct StitchedTurn {
    stitcher: Stitcher,
    end_sample: u64,
}

impl LiveTurn {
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

    pub(super) fn recognized_pause(&self) -> Option<RecognizedPause> {
        if let Some(Candidate::Recognized(window)) = &self.candidate {
            return Some(RecognizedPause {
                pause: window.pause,
                end_sample: window.end_sample,
            });
        }
        self.stitched.as_ref().map(|stitched| RecognizedPause {
            pause: None,
            end_sample: stitched.end_sample,
        })
    }

    pub(super) fn set_candidate(&mut self, window: AudioWindow, decoder: &mut LiveDecoder) {
        decoder.cancel_request();
        self.candidate = Some(Candidate::Pending(window));
    }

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

    pub(super) fn accept_decode(&mut self, window: RecognizedWindow) {
        self.candidate = Some(Candidate::Recognized(window));
    }

    pub(super) fn resume(&mut self, decoder: &mut LiveDecoder) {
        self.candidate = None;
        self.offered_preview = None;
        decoder.cancel_final_request();
    }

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

    pub(super) async fn rollover(
        &mut self,
        window: AudioWindow,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        self.set_candidate(window, decoder);
        self.retain_paused(decoder, transcripts).await
    }

    pub(super) async fn retain_paused(
        &mut self,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        let recognized = self.take_recognized(decoder).await?.ok_or(Error::Closed)?;
        self.append_window(recognized, transcripts).await
    }

    async fn append_window(
        &mut self,
        window: RecognizedWindow,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        if self
            .stitched
            .as_ref()
            .is_some_and(|stitched| window.start_sample >= stitched.end_sample)
        {
            if let Some(part) = self.stitched.take() {
                if let Some(segment) = part.stitcher.finish()? {
                    emit(transcripts, LiveEvent::Transcript(segment)).await?;
                }
            }
        }
        let word_timestamps = self.word_timestamps;
        let stitched = self.stitched.get_or_insert_with(|| StitchedTurn {
            stitcher: Stitcher::starting_at(window.start_sample)
                .with_word_timestamps(word_timestamps),
            end_sample: window.end_sample,
        });
        stitched.end_sample = window.end_sample;
        if let Some(segment) = stitched.stitcher.push(Window::from_recognition(
            window.recognition,
            window.start_sample,
            window.end_sample,
        ))? {
            emit(transcripts, LiveEvent::Transcript(segment)).await?;
        }
        Ok(())
    }

    pub(super) async fn finish(
        &mut self,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        decoder.cancel_partial_request();
        let recognized = self.take_recognized(decoder).await?;
        self.publish_final(recognized, transcripts).await
    }

    pub(super) async fn commit_ready(
        &mut self,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        let recognized = match self.candidate.take() {
            Some(Candidate::Recognized(window)) => Some(window),
            None if self.stitched.is_some() => None,
            _ => {
                return Err(Error::Model(
                    "endpoint released without a matching transcript".into(),
                ));
            }
        };
        decoder.cancel_request();
        self.publish_final(recognized, transcripts).await
    }

    async fn publish_final(
        &mut self,
        recognized: Option<RecognizedWindow>,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        if let Some(window) = recognized {
            if self.stitched.is_some() {
                self.append_window(window, transcripts).await?;
            } else {
                self.offered_preview = None;
                let RecognizedWindow {
                    recognition,
                    start_sample,
                    end_sample,
                    ..
                } = window;
                let window = Window::from_recognition(recognition, start_sample, end_sample);
                if let Some(segment) = window.into_segment(self.word_timestamps)? {
                    emit(transcripts, LiveEvent::Transcript(segment)).await?;
                }
                return emit(transcripts, LiveEvent::UtteranceCompleted { end_sample }).await;
            }
        }
        self.offered_preview = None;
        if let Some(stitched) = self.stitched.take() {
            if let Some(segment) = stitched.stitcher.finish()? {
                emit(transcripts, LiveEvent::Transcript(segment)).await?;
            }
            emit(
                transcripts,
                LiveEvent::UtteranceCompleted {
                    end_sample: stitched.end_sample,
                },
            )
            .await?;
        }
        Ok(())
    }

    async fn take_recognized(
        &mut self,
        decoder: &mut LiveDecoder,
    ) -> Result<Option<RecognizedWindow>> {
        self.start_candidate(decoder);
        while decoder.is_running() {
            if let Some(Decoded::Final(window)) = decoder.completed().await? {
                self.accept_decode(window);
            }
            self.start_candidate(decoder);
        }
        match self.candidate.take() {
            Some(Candidate::Recognized(window)) => Ok(Some(window)),
            None => Ok(None),
            Some(Candidate::Pending(_)) => Err(Error::Closed),
        }
    }
}

#[cfg(test)]
#[path = "turn_tests.rs"]
mod tests;
