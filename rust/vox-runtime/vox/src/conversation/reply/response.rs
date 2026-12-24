//! One agent reply: its text queue, its synthesized audio stream and its
//! pacing, and the interruption candidate that may hold it.

mod candidate;
mod evidence;
mod hold;
#[cfg(test)]
mod hold_extension_tests;
#[cfg(test)]
mod interruption_tests;
#[cfg(test)]
mod pacing_tests;
mod pump;
#[cfg(test)]
mod test_support;

use std::time::Duration;

use sherpa_onnx::LinearResampler;
use tokio::{sync::mpsc, task::JoinHandle, time::Instant};
use vox_tts::Pcm;

pub(in crate::conversation) use self::evidence::strong_non_echo;
pub(super) use self::{candidate::Candidate, evidence::EarlyEvidence};
use crate::grpc::wire::ConversationAudioDelta;
use crate::synthesis::{OpenedReply, ReplyOutput};

const PLAYOUT_TIMER_GRACE: Duration = Duration::from_millis(5);

/// The response and generation ids a reply is reported under.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::conversation) struct Identity {
    /// The response id.
    pub response: String,
    /// The generation id.
    pub generation: String,
}

/// An active reply, from `response.start` until it finishes or is cancelled.
pub(super) struct Response {
    /// The ids the reply is reported under.
    pub id: Identity,
    /// The effective voice and format of the reply.
    pub output: ReplyOutput,
    /// Whether user speech may interrupt the reply.
    pub interruptible: bool,
    /// The user speech currently holding the reply, if any.
    pub candidate: Option<Candidate>,
    text: Option<mpsc::UnboundedSender<String>>,
    worker: JoinHandle<()>,
    generated: String,
    sequence: u32,
    audio_rate: u32,
    synthesis_rate: u32,
    resampler: Option<LinearResampler>,
    next_audio: Instant,
    /// Whether synthesis has produced its last audio.
    pub synthesis_done: bool,
}

/// One synthesis event of a reply.
pub(in crate::conversation) enum Output {
    /// A span of reply text started; its audio follows.
    SpanStarted(String),
    /// Reply audio.
    Audio(Pcm),
    /// The current span ends at this sample of the reply's audio.
    SpanSized(u64),
    /// Synthesis finished.
    Done,
    /// Synthesis failed with this message.
    Failed(String),
}

/// A synthesis event tagged with the reply it belongs to.
pub(in crate::conversation) struct ResponseEvent {
    /// The reply the event belongs to.
    pub id: Identity,
    /// What synthesis produced.
    pub output: Output,
}

impl Response {
    /// Opens a reply on `reply`'s synthesis, resampling its audio to
    /// `audio_rate`, and starts the worker that sends its events to `sink`.
    pub fn start(
        reply: OpenedReply,
        audio_rate: u32,
        generation: String,
        interruptible: bool,
        sink: mpsc::Sender<ResponseEvent>,
    ) -> vox_tts::Result<Self> {
        let synthesis_rate = reply.sample_rate;
        let resampler = if synthesis_rate == audio_rate {
            None
        } else {
            Some(
                LinearResampler::create(synthesis_rate as i32, audio_rate as i32).ok_or_else(
                    || vox_tts::Error::Model("could not initialize reply resampler".into()),
                )?,
            )
        };
        let id = Identity {
            response: uuid::Uuid::new_v4().to_string(),
            generation,
        };
        let (text, commands) = mpsc::unbounded_channel();
        let worker = tokio::spawn(pump::pump_response(
            id.clone(),
            reply.input,
            reply.audio,
            commands,
            sink,
        ));
        Ok(Self {
            id,
            output: reply.effective,
            interruptible,
            candidate: None,
            text: Some(text),
            worker,
            generated: String::new(),
            sequence: 0,
            audio_rate,
            synthesis_rate,
            resampler,
            next_audio: Instant::now(),
            synthesis_done: false,
        })
    }

    /// Queues reply text for synthesis.
    ///
    /// An empty delta is rejected, as in Python Vox. Deltas are queued without
    /// waiting, so a burst of text is never dropped; the 64 KiB response text
    /// limit bounds the queue.
    pub fn delta(&mut self, text: String) -> Result<(), &'static str> {
        if self.is_committed() || text.len() > 4096 {
            return Err("expected a response delta of at most 4 KiB before commit");
        }
        if text.is_empty() {
            return Err("response.delta requires 'delta' text");
        }
        if self.generated.len() + text.len() > 65536 {
            return Err("response text limit exceeded");
        }
        self.text
            .as_ref()
            .ok_or("response input is closed")?
            .send(text.clone())
            .map_err(|_| "response input is closed")?;
        self.generated.push_str(&text);
        Ok(())
    }

    /// Closes the reply's text input; returns whether it was still open.
    pub fn commit(&mut self) -> bool {
        self.text.take().is_some()
    }

    /// Whether the reply's text is complete.
    pub fn is_committed(&self) -> bool {
        self.text.is_none()
    }

    /// When the next audio packet is due, pacing output to real time.
    pub fn next_audio_at(&self) -> Instant {
        self.next_audio
    }

    /// The sequence number of the last audio packet produced.
    pub fn last_sequence(&self) -> u32 {
        self.sequence
    }

    /// Advances the pacing clock by the duration of `samples` sent at
    /// `sent_at`, resetting it when sending fell behind.
    pub fn audio_sent(&mut self, samples: usize, sent_at: Instant) {
        let duration = Duration::from_secs_f64(samples as f64 / f64::from(self.audio_rate));
        let lateness = sent_at.saturating_duration_since(self.next_audio);
        if self.sequence == 1 || lateness > PLAYOUT_TIMER_GRACE.min(duration / 2) {
            self.next_audio = sent_at;
        }
        self.next_audio += duration;
    }

    /// Resamples synthesized audio to the output rate and encodes it as the
    /// next PCM16 packet, or `None` when no whole sample is ready yet.
    pub fn encode_audio(
        &mut self,
        pcm: Pcm,
    ) -> Result<Option<ConversationAudioDelta>, &'static str> {
        if pcm.sample_rate != self.synthesis_rate {
            return Err("unexpected synthesis sample rate");
        }
        let samples = if let Some(resampler) = &self.resampler {
            resampler.resample(&pcm.samples, false)
        } else {
            pcm.samples
        };
        self.encode_samples(samples)
    }

    /// Encodes the resampler's remaining tail as the final packet.
    pub fn flush_audio(&mut self) -> Result<Option<ConversationAudioDelta>, &'static str> {
        let samples = self
            .resampler
            .take()
            .map(|resampler| resampler.resample(&[], true))
            .unwrap_or_default();
        self.encode_samples(samples)
    }

    /// The output sample that corresponds to synthesis sample `source_sample`.
    pub fn playout_boundary(&self, source_sample: u64) -> u64 {
        (source_sample * u64::from(self.audio_rate)).div_ceil(u64::from(self.synthesis_rate))
    }

    fn encode_samples(
        &mut self,
        samples: Vec<f32>,
    ) -> Result<Option<ConversationAudioDelta>, &'static str> {
        let audio: Vec<_> = samples
            .into_iter()
            .flat_map(|sample| vox_runtime::pcm::f32_to_i16(sample).to_le_bytes())
            .collect();
        if audio.is_empty() {
            return Ok(None);
        }
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or("response audio sequence exhausted")?;
        Ok(Some(ConversationAudioDelta {
            audio,
            sample_rate: self.audio_rate,
            response_id: self.id.response.clone(),
            sequence: self.sequence,
        }))
    }
}

impl Drop for Response {
    fn drop(&mut self) {
        self.worker.abort();
    }
}

#[cfg(test)]
mod tests {
    use vox_tts::Pcm;

    use super::test_support::response_with_text;

    #[tokio::test]
    async fn reply_audio_is_little_endian_pcm16_scaled_by_32767_and_truncated() {
        let mut response = response_with_text("");
        let audio = response
            .encode_audio(Pcm {
                samples: vec![0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 0.25, -0.0001],
                sample_rate: 24_000,
            })
            .unwrap()
            .unwrap();
        let expected: Vec<u8> = [0_i16, 16383, -16383, 32767, -32767, 32767, -32767, 8191, -3]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        assert_eq!(audio.audio, expected);
        assert_eq!((audio.sample_rate, audio.sequence), (24_000, 1));
    }
}
