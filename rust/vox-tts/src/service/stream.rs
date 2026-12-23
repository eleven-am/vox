//! The caller's halves of one synthesis: the text input and the event output.

use tokio::{
    sync::mpsc,
    task::{AbortHandle, JoinHandle},
};
use unicode_segmentation::UnicodeSegmentation;

use crate::{
    text::{valid_input, MAX_INPUT_BYTES},
    Error, Event, Result,
};

/// One message from [`TextInput`] to the synthesis worker.
pub(super) enum Packet {
    /// More text.
    Text(String),
    /// Speak everything buffered so far.
    Boundary,
    /// The text is complete.
    End,
}

/// Sends text into a synthesis.
///
/// Dropping the input without calling [`TextInput::finish`] aborts the synthesis.
pub struct TextInput {
    text: mpsc::Sender<Packet>,
    abort: Option<AbortHandle>,
}

impl TextInput {
    pub(super) fn new(text: mpsc::Sender<Packet>, abort: AbortHandle) -> Self {
        Self {
            text,
            abort: Some(abort),
        }
    }

    /// Queues a text packet; fails with [`Error::Invalid`] for invalid or
    /// oversized text and [`Error::Closed`] once the synthesis ended.
    pub async fn send(&mut self, text: &str) -> Result<()> {
        if !valid_input(text) {
            return Err(Error::Invalid("invalid or oversized text packet"));
        }
        if !text.is_empty() {
            let slot = self.text.reserve().await.map_err(|_| Error::Closed)?;
            slot.send(Packet::Text(text.into()));
        }
        Ok(())
    }

    /// Ends the text; the synthesis speaks what remains and completes.
    pub async fn finish(mut self) -> Result<()> {
        let result = self.text.send(Packet::End).await.map_err(|_| Error::Closed);
        self.abort = None;
        result
    }

    /// Asks the synthesis to speak all buffered text now.
    pub async fn flush_boundary(&mut self) -> Result<()> {
        self.text
            .send(Packet::Boundary)
            .await
            .map_err(|_| Error::Closed)
    }
}

impl Drop for TextInput {
    fn drop(&mut self) {
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
    }
}

/// Receives a synthesis's events.
///
/// Dropping it aborts the synthesis.
pub struct Synthesis {
    events: mpsc::Receiver<Event>,
    worker: Option<JoinHandle<Result<()>>>,
    feeder: Option<JoinHandle<()>>,
}

impl Synthesis {
    pub(super) fn new(events: mpsc::Receiver<Event>, worker: JoinHandle<Result<()>>) -> Self {
        Self {
            events,
            worker: Some(worker),
            feeder: None,
        }
    }

    /// Writes all of `text` into `input` in the background, then finishes it.
    pub(super) fn feed(&mut self, input: TextInput, text: String) {
        self.feeder = Some(tokio::spawn(send_text(input, text)));
    }

    /// Waits for the next event; `Ok(None)` after the synthesis completed.
    ///
    /// Returns the synthesis's error when it failed, [`Error::Cancelled`] when
    /// it was aborted, and [`Error::Closed`] when called after the end.
    pub async fn next_event(&mut self) -> Result<Option<Event>> {
        if let Some(event) = self.events.recv().await {
            return Ok(Some(event));
        }
        let worker = self.worker.as_mut().ok_or(Error::Closed)?;
        let result = worker.await;
        self.worker = None;
        match result {
            Ok(result) => result.map(|()| None),
            Err(error) if error.is_cancelled() => Err(Error::Cancelled),
            Err(error) => Err(Error::Model(format!("synthesis task failed: {error}"))),
        }
    }
}

impl Drop for Synthesis {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
        if let Some(feeder) = self.feeder.take() {
            feeder.abort();
        }
    }
}

async fn send_text(mut input: TextInput, text: String) {
    let mut start = 0;
    for (index, grapheme) in text.grapheme_indices(true) {
        if index + grapheme.len() - start > MAX_INPUT_BYTES {
            if input.send(&text[start..index]).await.is_err() {
                input.abort = None;
                return;
            }
            start = index;
        }
    }
    if input.send(&text[start..]).await.is_err() {
        input.abort = None;
        return;
    }
    let _ = input.finish().await;
}
