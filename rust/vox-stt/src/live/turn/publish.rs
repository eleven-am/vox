//! Publishing the utterance: waiting for its last decode, stitching windows
//! across long pauses, and emitting its transcripts and completion.

use tokio::sync::mpsc;

use super::{stitched::StitchedTurn, Candidate, LiveTurn};
use crate::{
    live::{
        decoded::{Decoded, RecognizedWindow},
        decoder::LiveDecoder,
        events::{emit, LiveEvent},
        window::AudioWindow,
    },
    stitch::Window,
    Error, Result,
};

impl LiveTurn {
    /// Stitches the current audio as `window` because the utterance outgrew
    /// one decode window.
    pub(in crate::live) async fn rollover(
        &mut self,
        window: AudioWindow,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        self.set_candidate(window, decoder);
        self.retain_paused(decoder, transcripts).await
    }

    /// Waits for the pending window's decode and stitches it on.
    pub(in crate::live) async fn retain_paused(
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
        if let Some(part) = self
            .stitched
            .take_if(|stitched| stitched.ends_before(&window))
        {
            if let Some(segment) = part.finish()? {
                emit(transcripts, LiveEvent::Transcript(segment)).await?;
            }
        }
        let word_timestamps = self.word_timestamps;
        let stitched = self
            .stitched
            .get_or_insert_with(|| StitchedTurn::new(window.start_sample, word_timestamps));
        if let Some(segment) = stitched.push(window)? {
            emit(transcripts, LiveEvent::Transcript(segment)).await?;
        }
        Ok(())
    }

    /// Waits for the last decode and publishes the utterance.
    pub(in crate::live) async fn finish(
        &mut self,
        decoder: &mut LiveDecoder,
        transcripts: &mpsc::Sender<LiveEvent>,
    ) -> Result<()> {
        decoder.cancel_partial_request();
        let recognized = self.take_recognized(decoder).await?;
        self.publish_final(recognized, transcripts).await
    }

    /// Publishes the utterance from its recognized pause window, which must
    /// exist unless the utterance is stitched.
    pub(in crate::live) async fn commit_ready(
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
            let end_sample = stitched.end_sample();
            if let Some(segment) = stitched.finish()? {
                emit(transcripts, LiveEvent::Transcript(segment)).await?;
            }
            emit(transcripts, LiveEvent::UtteranceCompleted { end_sample }).await?;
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
