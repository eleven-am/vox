//! The client's microphone PCM, validated and forwarded to recognition.

use tokio::{sync::mpsc, task::JoinHandle};
use vox_stt::LiveInput;

use super::error::Error;
use crate::grpc::wire;

/// Forwards decoded PCM packets to the recognizer on a worker task, so a slow
/// recognizer applies backpressure without blocking the conversation loop.
pub(super) struct AudioFeed {
    input: Option<mpsc::Sender<Vec<i16>>>,
    worker: JoinHandle<()>,
}

impl AudioFeed {
    /// Starts the worker that feeds `input`; it finishes recognition when the
    /// feed is finished or dropped.
    pub(super) fn new(mut input: LiveInput) -> Self {
        let (sender, mut receiver) = mpsc::channel::<Vec<i16>>(8);
        let worker = tokio::spawn(async move {
            while let Some(pcm) = receiver.recv().await {
                if input.send_pcm16(&pcm).await.is_err() {
                    return;
                }
            }
            let _ = input.finish().await;
        });
        Self {
            input: Some(sender),
            worker,
        }
    }

    /// Decodes one `input_audio_buffer.append` packet: complete PCM16 samples
    /// at the session rate, at most 200 ms long.
    pub(super) fn decode_packet(
        packet: wire::ConversationAudioAppend,
        sample_rate: u32,
    ) -> Result<Vec<i16>, &'static str> {
        if packet.sample_rate != 0 && packet.sample_rate != sample_rate {
            return Err("PCM sample rate must match session_update");
        }
        if packet.pcm16.is_empty()
            || !packet.pcm16.len().is_multiple_of(2)
            || packet.pcm16.len() > sample_rate as usize * 2 / 5
        {
            return Err("expected a complete PCM16 packet of at most 200 ms");
        }
        Ok(packet
            .pcm16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| i16::from_le_bytes([p[0], p[1]]))
            .collect())
    }

    /// Waits for room in the recognizer queue and moves `pending` into it.
    pub(super) async fn flush_pending(&self, pending: &mut Option<Vec<i16>>) -> Result<(), Error> {
        let sender = self
            .input
            .as_ref()
            .ok_or_else(|| Error::Unavailable("conversation PCM input is closed".into()))?;
        let slot = sender
            .reserve()
            .await
            .map_err(|_| Error::Unavailable("conversation PCM input is closed".into()))?;
        if let Some(pcm) = pending.take() {
            slot.send(pcm);
        }
        Ok(())
    }

    /// Ends the input; recognition finishes once queued audio is consumed.
    pub(super) fn finish(&mut self) {
        self.input.take();
    }
}

impl Drop for AudioFeed {
    fn drop(&mut self) {
        self.worker.abort();
    }
}
