//! The caller's two halves of a live session: the audio input and the event output.

use std::sync::Arc;

use tokio::{
    sync::{mpsc, watch, OwnedSemaphorePermit},
    task::{AbortHandle, JoinHandle},
};

use super::{
    events::{EvidenceControl, EvidenceRequest, LiveEvent},
    session::LiveFormat,
};
use crate::{Error, RecordingFormat, Result, MAX_LIVE_ENCODED_BYTES, SAMPLE_RATE};

const MAX_PACKET_MS: usize = 200;

/// One packet handed from [`LiveInput`] to the session worker.
pub(super) enum Input {
    /// Interleaved 16-bit PCM at `rate` in the session's channel layout.
    Pcm { values: Vec<i16>, rate: u32 },
    /// Audio already decoded to 16 kHz mono.
    Normalized(Vec<f32>),
    /// The caller finished sending audio.
    End,
}

/// Sends audio into a live session.
///
/// Dropping the input without calling [`LiveInput::finish`] aborts the session.
pub struct LiveInput {
    samples: mpsc::Sender<Input>,
    abort: Option<AbortHandle>,
    format: LiveFormat,
    evidence: watch::Sender<Option<EvidenceRequest>>,
    slot: Arc<OwnedSemaphorePermit>,
}

impl LiveInput {
    pub(super) fn new(
        samples: mpsc::Sender<Input>,
        abort: AbortHandle,
        format: LiveFormat,
        evidence: watch::Sender<Option<EvidenceRequest>>,
        slot: Arc<OwnedSemaphorePermit>,
    ) -> Self {
        Self {
            samples,
            abort: Some(abort),
            format,
            evidence,
            slot,
        }
    }

    /// Decodes one encoded audio message of up to 512 KiB and queues its audio.
    ///
    /// Fails with [`Error::InvalidAudio`] for an empty, oversized or
    /// undecodable message, and with [`Error::Closed`] once the session ended.
    pub async fn send_encoded(
        &mut self,
        data: &[u8],
        format: Option<RecordingFormat>,
    ) -> Result<()> {
        if data.is_empty() || data.len() > MAX_LIVE_ENCODED_BYTES {
            return Err(Error::InvalidAudio(
                "Expected an encoded audio message up to 512 KiB",
            ));
        }
        let mut audio = crate::recording::decode_audio_chunk(
            data,
            self.slot.clone(),
            format,
            SAMPLE_RATE as usize * 2,
        )
        .await?;
        crate::recording::normalize_encoded(&mut audio);
        for chunk in audio.chunks(SAMPLE_RATE as usize * MAX_PACKET_MS / 1000) {
            self.samples
                .send(Input::Normalized(chunk.to_vec()))
                .await
                .map_err(|_| Error::Closed)?;
        }
        Ok(())
    }

    /// Returns the handle that starts and revokes interruption-evidence requests.
    pub fn evidence_control(&self) -> EvidenceControl {
        EvidenceControl(self.evidence.clone())
    }

    /// Queues interleaved PCM at the session's own sample rate.
    pub async fn send_pcm16(&mut self, interleaved: &[i16]) -> Result<()> {
        self.send_pcm16_at_rate(interleaved, self.format.sample_rate)
            .await
    }

    /// Queues interleaved PCM at `rate`, which may differ from packet to packet.
    ///
    /// Fails with [`Error::InvalidAudio`] unless the packet holds complete
    /// frames, at most 200 ms of them, at 8–48 kHz; with [`Error::Closed`]
    /// once the session ended.
    pub async fn send_pcm16_at_rate(&mut self, interleaved: &[i16], rate: u32) -> Result<()> {
        let channels = self.format.channels as usize;
        if !(8_000..=48_000).contains(&rate)
            || interleaved.is_empty()
            || !interleaved.len().is_multiple_of(channels)
            || interleaved.len() / channels > rate as usize * MAX_PACKET_MS / 1000
        {
            return Err(Error::InvalidAudio(
                "expected complete PCM frames, at most 200 ms per packet",
            ));
        }
        let slot = self.samples.reserve().await.map_err(|_| Error::Closed)?;
        slot.send(Input::Pcm {
            values: interleaved.to_vec(),
            rate,
        });
        Ok(())
    }

    /// Ends the audio; the session publishes its last utterance and closes.
    pub async fn finish(mut self) -> Result<()> {
        self.samples
            .send(Input::End)
            .await
            .map_err(|_| Error::Closed)?;
        self.abort = None;
        Ok(())
    }
}

impl Drop for LiveInput {
    fn drop(&mut self) {
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
    }
}

/// Receives a live session's events.
///
/// Dropping the output aborts the session.
pub struct LiveOutput {
    segments: mpsc::Receiver<LiveEvent>,
    worker: Option<JoinHandle<Result<()>>>,
}

impl LiveOutput {
    pub(super) fn new(segments: mpsc::Receiver<LiveEvent>, worker: JoinHandle<Result<()>>) -> Self {
        Self {
            segments,
            worker: Some(worker),
        }
    }

    /// Waits for the next event; `Ok(None)` after the session finished cleanly.
    ///
    /// Returns the worker's error when the session failed, [`Error::Cancelled`]
    /// when it was aborted, and [`Error::Closed`] when called after the end.
    pub async fn next_event(&mut self) -> Result<Option<LiveEvent>> {
        if let Some(segment) = self.segments.recv().await {
            return Ok(Some(segment));
        }
        let Some(worker) = &mut self.worker else {
            return Err(Error::Closed);
        };
        let outcome = worker.await;
        self.worker = None;
        match outcome {
            Ok(result) => result.map(|()| None),
            Err(error) if error.is_cancelled() => Err(Error::Cancelled),
            Err(error) => Err(Error::Model(format!("live STT worker failed: {error}"))),
        }
    }
}

impl Drop for LiveOutput {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
    }
}
