//! The reply audio waiting to be sent to the browser, and the playout
//! history of what was actually sent.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use tokio::sync::Notify;

use super::{FRAME, RATE};
use crate::{
    conversation::{
        spoken_history::{History, Snapshot},
        Error, OutputPlayout,
    },
    grpc::wire,
};

const MAX_SAMPLES: usize = FRAME * 32;

/// The playout queue of the current reply, shared by the conversation and
/// the audio sender.
#[derive(Default)]
pub(in crate::rtc) struct Playout {
    state: Mutex<Queue>,
    changed: Notify,
}

#[derive(Default)]
struct Queue {
    response: Option<Arc<str>>,
    history: Option<History>,
    suspended: Option<u64>,
    frames: VecDeque<i16>,
    sequence: u32,
    awaiting_send: bool,
}

/// A cleared reply: its playout history and how many queued samples were
/// dropped without being sent.
struct Cleared {
    history: Option<History>,
    dropped_samples: usize,
}

/// One 20 ms frame of playout and the reply samples it carries.
pub(super) struct Frame {
    /// The 48 kHz mono samples to send.
    pub(super) pcm: [i16; FRAME],
    from_response: Option<Arc<str>>,
    response_samples: usize,
}

impl Playout {
    /// Empties the queue of `response` and stops tracking it; `None` when
    /// another reply is current or the queue is unavailable.
    fn clear(&self, response: &str) -> Option<Cleared> {
        let mut queue = self.state.lock().ok()?;
        if queue.response.as_deref() != Some(response) {
            return None;
        }
        let previous = std::mem::take(&mut *queue);
        self.changed.notify_one();
        Some(Cleared {
            history: previous.history,
            dropped_samples: previous.frames.len(),
        })
    }

    /// Gives up on the frame the stopped sender took: it was never sent, so
    /// the playout history stops tracking the playing span.
    pub(in crate::rtc) fn sender_aborted(&self) {
        if let Ok(mut queue) = self.state.lock() {
            if queue.awaiting_send {
                queue.awaiting_send = false;
                if let Some(history) = &mut queue.history {
                    history.stop_tracking_tail();
                }
                self.changed.notify_one();
            }
        }
    }

    /// Queues a reply audio packet; packets of an earlier reply are dropped.
    pub(in crate::rtc) fn enqueue(&self, audio: wire::ConversationAudioDelta) -> Result<(), Error> {
        if audio.sample_rate != RATE || !audio.audio.len().is_multiple_of(2) {
            return Err(Error::Invalid(
                "RTC playout requires 48 kHz mono PCM".into(),
            ));
        }
        let samples = audio
            .audio
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]));
        let mut queue = self
            .state
            .lock()
            .map_err(|_| Error::Internal("RTC playout unavailable".into()))?;
        if queue.response.as_deref() != Some(audio.response_id.as_str()) {
            return Ok(());
        }
        if samples.len() > MAX_SAMPLES - queue.frames.len() {
            return Err(Error::Busy("RTC playout queue is full".into()));
        }
        queue.frames.extend(samples);
        queue.sequence = queue.sequence.max(audio.sequence);
        Ok(())
    }

    /// Holds the reply's audio for interruption candidate `owner`.
    pub(in crate::rtc) fn suspend(&self, response: &str, owner: u64) {
        let queued_samples = match self.state.lock() {
            Ok(mut queue) if queue.response.as_deref() == Some(response) => {
                queue.suspended = Some(owner);
                queue.frames.len()
            }
            _ => return,
        };
        tracing::info!(response, owner, queued_samples, "RTC reply audio suspended");
    }

    /// Releases the hold of candidate `owner`; another owner's hold stays.
    pub(in crate::rtc) fn resume(&self, response: &str, owner: u64) {
        let queued_samples = match self.state.lock() {
            Ok(mut queue)
                if queue.response.as_deref() == Some(response)
                    && queue.suspended == Some(owner) =>
            {
                queue.suspended = None;
                self.changed.notify_one();
                queue.frames.len()
            }
            _ => return,
        };
        tracing::info!(response, owner, queued_samples, "RTC reply audio resumed");
    }

    /// Takes the next 20 ms frame, padded with silence; empty while held.
    pub(super) fn frame(&self) -> Result<Frame, Error> {
        let mut frame = Frame {
            pcm: [0; FRAME],
            from_response: None,
            response_samples: 0,
        };
        let mut queue = self
            .state
            .lock()
            .map_err(|_| Error::Internal("RTC playout unavailable".into()))?;
        if queue.suspended.is_none() && !queue.frames.is_empty() {
            frame.from_response = queue.response.clone();
            queue.awaiting_send = true;
            for sample in &mut frame.pcm {
                let Some(next) = queue.frames.pop_front() else {
                    break;
                };
                *sample = next;
                frame.response_samples += 1;
            }
        }
        Ok(frame)
    }

    /// Records that `frame` was sent, crediting it to the reply it came from.
    pub(super) fn sent(&self, frame: &Frame) -> Result<(), Error> {
        let mut queue = self
            .state
            .lock()
            .map_err(|_| Error::Internal("RTC playout unavailable".into()))?;
        if let (Some(response), Some(sent)) = (&queue.response, &frame.from_response) {
            if Arc::ptr_eq(response, sent) {
                if let Some(history) = &mut queue.history {
                    history.observe_sent(&frame.pcm[..frame.response_samples]);
                }
                queue.awaiting_send = false;
                self.changed.notify_one();
            }
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl OutputPlayout for Playout {
    fn begin(&self, response: &str) {
        if let Ok(mut queue) = self.state.lock() {
            *queue = Queue {
                response: Some(Arc::from(response)),
                history: Some(History::new(RATE)),
                ..Queue::default()
            };
            self.changed.notify_one();
        }
    }

    fn start_span(&self, response: &str, text: String) {
        if let Ok(mut queue) = self.state.lock() {
            if queue.response.as_deref() == Some(response) {
                if let Some(history) = &mut queue.history {
                    history.start_span(text);
                }
            }
        }
    }

    fn size_span(&self, response: &str, through_sample: u64) {
        if let Ok(mut queue) = self.state.lock() {
            if queue.response.as_deref() == Some(response) {
                if let Some(history) = &mut queue.history {
                    history.size_span(through_sample);
                }
            }
        }
    }

    fn clear_and_snapshot(&self, response: &str) -> Option<Snapshot> {
        let cleared = self.clear(response)?;
        tracing::info!(
            response,
            dropped_samples = cleared.dropped_samples,
            "RTC reply audio cleared"
        );
        Some(cleared.history?.snapshot())
    }

    async fn drained(&self, response: &str, through_sequence: u32) {
        if through_sequence == 0 {
            return;
        }
        loop {
            let changed = self.changed.notified();
            if self.state.lock().is_ok_and(|queue| {
                queue.response.as_deref() == Some(response)
                    && queue.sequence >= through_sequence
                    && queue.frames.is_empty()
                    && !queue.awaiting_send
            }) {
                return;
            }
            changed.await;
        }
    }
}

#[cfg(test)]
mod tests;
