use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Duration,
};

use opus::{Application, Channels, Decoder, Encoder};
use rtc::rtp::{header::Header, packet::Packet};
use tokio::{
    sync::{mpsc, Notify},
    time::{interval, MissedTickBehavior},
};
use webrtc::media_stream::{
    track_local::{static_rtp::TrackLocalStaticRTP, TrackLocal},
    track_remote::{TrackRemote, TrackRemoteEvent},
};

use super::echo::EchoCancellerSession;
use crate::{
    conversation::{
        spoken_history::{History, Snapshot},
        Error, OutputPlayout,
    },
    grpc::wire::{self, converse_client_message::Msg as Command},
};

pub(super) const RATE: u32 = 48_000;
const FRAME: usize = 960;
const MAX_SAMPLES: usize = FRAME * 32;

#[derive(Default)]
pub(super) struct Playout {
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

struct Frame {
    pcm: [i16; FRAME],
    from_response: Option<Arc<str>>,
    response_samples: usize,
}

impl Playout {
    pub(super) fn sender_aborted(&self) {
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

    pub(super) fn enqueue(&self, audio: wire::ConversationAudioDelta) -> Result<(), Error> {
        if audio.sample_rate != RATE || audio.audio.len() % 2 != 0 {
            return Err(Error::Invalid(
                "RTC playout requires 48 kHz mono PCM".into(),
            ));
        }
        let samples = audio
            .audio
            .chunks_exact(2)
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

    pub(super) fn suspend(&self, response: &str, owner: u64) {
        if let Ok(mut queue) = self.state.lock() {
            if queue.response.as_deref() == Some(response) {
                queue.suspended = Some(owner);
            }
        }
    }

    pub(super) fn resume(&self, response: &str, owner: u64) {
        if let Ok(mut queue) = self.state.lock() {
            if queue.response.as_deref() == Some(response) && queue.suspended == Some(owner) {
                queue.suspended = None;
                self.changed.notify_one();
            }
        }
    }

    fn frame(&self) -> Result<Frame, Error> {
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

    fn sent(&self, frame: &Frame) -> Result<(), Error> {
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
        let history = {
            let mut queue = self.state.lock().ok()?;
            if queue.response.as_deref() != Some(response) {
                return None;
            }
            let previous = std::mem::take(&mut *queue);
            self.changed.notify_one();
            previous.history
        }?;
        Some(history.snapshot())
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

pub(super) async fn send_audio(
    playout: Arc<Playout>,
    track: Arc<TrackLocalStaticRTP>,
    ssrc: u32,
    payload_type: u8,
    echo: Arc<EchoCancellerSession>,
) -> Result<(), Error> {
    let mut encoder = Encoder::new(RATE, Channels::Mono, Application::Voip).map_err(codec_error)?;
    let mut tick = interval(Duration::from_millis(20));
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut sequence = 0u16;
    let mut timestamp = 0u32;
    loop {
        tick.tick().await;
        let frame = playout.frame()?;
        let payload = encoder.encode_vec(&frame.pcm, 1275).map_err(codec_error)?;
        let packet = Packet {
            header: Header {
                version: 2,
                payload_type,
                sequence_number: sequence,
                timestamp,
                ssrc,
                ..Default::default()
            },
            payload: payload.into(),
        };
        tokio::time::timeout(Duration::from_secs(2), track.write_rtp(packet))
            .await
            .map_err(|_| Error::Deadline("RTC audio sender stalled".into()))?
            .map_err(|_| Error::Unavailable("RTC audio sender closed".into()))?;
        playout.sent(&frame)?;
        echo.remember_playout(&frame.pcm)?;
        sequence = sequence.wrapping_add(1);
        timestamp = timestamp.wrapping_add(FRAME as u32);
    }
}

pub(super) async fn receive_audio(
    track: Arc<dyn TrackRemote>,
    input: mpsc::Sender<Command>,
    echo: Arc<EchoCancellerSession>,
) -> Result<(), Error> {
    let mut decoder = Decoder::new(RATE, Channels::Mono).map_err(codec_error)?;
    let mut samples = [0i16; 5760];
    let mut next_timestamp = None;
    while let Some(event) = track.poll().await {
        let packet = match event {
            TrackRemoteEvent::OnRtpPacket(packet) => packet,
            TrackRemoteEvent::OnEnded | TrackRemoteEvent::OnError => {
                return Err(Error::Unavailable("RTC microphone track ended".into()));
            }
            _ => continue,
        };
        let timestamp = packet.header.timestamp;
        if let Some(expected) = next_timestamp {
            let gap = timestamp.wrapping_sub(expected) as i32;
            if gap < 0 {
                continue;
            }
            if gap > 0 {
                append_pcm(&input, vec![0; (gap as usize).min(samples.len()) * 2]).await?;
            }
        }
        let count = decoder
            .decode(&packet.payload, &mut samples, false)
            .map_err(codec_error)?;
        next_timestamp = Some(timestamp.wrapping_add(count as u32));
        let cleaned = echo.clean_mic(&samples[..count])?;
        let pcm16 = cleaned.into_iter().flat_map(i16::to_le_bytes).collect();
        append_pcm(&input, pcm16).await?;
    }
    Err(Error::Unavailable("RTC microphone track closed".into()))
}

async fn append_pcm(input: &mpsc::Sender<Command>, pcm16: Vec<u8>) -> Result<(), Error> {
    tokio::time::timeout(
        Duration::from_secs(2),
        input.send(Command::AudioAppend(wire::ConversationAudioAppend {
            pcm16,
            sample_rate: RATE,
        })),
    )
    .await
    .map_err(|_| Error::Busy("RTC microphone queue stalled".into()))?
    .map_err(|_| Error::Closed("RTC session ended".into()))
}

fn codec_error(_: opus::Error) -> Error {
    Error::Internal("RTC Opus codec failed".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn suspend_preserves_audio_and_stale_owner_cannot_resume_or_clear_a_reply() {
        let out = Playout::default();
        out.begin("next");
        out.enqueue(wire::ConversationAudioDelta {
            audio: vec![7, 0],
            sample_rate: RATE,
            response_id: "next".into(),
            sequence: 1,
        })
        .unwrap();
        out.suspend("next", 2);
        out.resume("next", 1);
        out.clear_and_snapshot("old");
        assert_eq!(out.frame().unwrap().pcm[0], 0);
        out.resume("next", 2);
        assert_eq!(out.frame().unwrap().pcm[0], 7);
        assert_eq!(out.frame().unwrap().pcm[0], 0);
    }

    #[test]
    fn confirmed_clear_disarms_the_response_before_stale_pcm_can_arrive() {
        let out = Playout::default();
        let audio = wire::ConversationAudioDelta {
            audio: vec![7, 0],
            sample_rate: RATE,
            response_id: "cancelled".into(),
            sequence: 1,
        };
        out.begin("cancelled");
        out.enqueue(audio.clone()).unwrap();
        out.clear_and_snapshot("cancelled");
        out.enqueue(audio).unwrap();
        assert_eq!(out.frame().unwrap().pcm[0], 0);
    }

    #[tokio::test]
    async fn completion_waits_for_the_last_expected_audio_to_be_sent() {
        let out = Playout::default();
        out.begin("reply");
        let mut drained = std::pin::pin!(out.drained("reply", 1));
        assert!(tokio::time::timeout(Duration::ZERO, drained.as_mut())
            .await
            .is_err());
        out.enqueue(wire::ConversationAudioDelta {
            audio: vec![7, 0],
            sample_rate: RATE,
            response_id: "reply".into(),
            sequence: 1,
        })
        .unwrap();
        assert!(tokio::time::timeout(Duration::ZERO, drained.as_mut())
            .await
            .is_err());
        let frame = out.frame().unwrap();
        assert_eq!(frame.pcm[0], 7);
        assert!(tokio::time::timeout(Duration::ZERO, drained.as_mut())
            .await
            .is_err());
        out.sent(&frame).unwrap();
        tokio::time::timeout(Duration::from_secs(1), drained)
            .await
            .unwrap();
    }

    #[test]
    fn a_late_send_never_credits_the_replacement_and_padding_is_not_playout() {
        let out = Playout::default();
        let packet = |response: &str| wire::ConversationAudioDelta {
            audio: vec![7, 0],
            sample_rate: RATE,
            response_id: response.into(),
            sequence: 1,
        };
        out.begin("old");
        out.start_span("old", "Old.".into());
        out.size_span("old", 1);
        out.enqueue(packet("old")).unwrap();
        let late = out.frame().unwrap();
        assert_eq!(late.response_samples, 1);
        assert_eq!(out.clear_and_snapshot("old").unwrap().completed_text(), "");

        out.begin("next");
        out.start_span("next", "Next.".into());
        out.size_span("next", 2);
        out.enqueue(packet("next")).unwrap();
        let frame = out.frame().unwrap();
        out.sent(&late).unwrap();
        out.sent(&frame).unwrap();
        assert_eq!(out.clear_and_snapshot("next").unwrap().completed_text(), "");
    }

    #[test]
    fn clearing_after_the_final_sent_sample_keeps_the_complete_span() {
        let out = Playout::default();
        out.begin("finished");
        out.start_span("finished", "Already sent.".into());
        out.size_span("finished", 1);
        out.enqueue(wire::ConversationAudioDelta {
            audio: vec![7, 0],
            sample_rate: RATE,
            response_id: "finished".into(),
            sequence: 1,
        })
        .unwrap();
        out.sent(&out.frame().unwrap()).unwrap();
        assert_eq!(
            out.clear_and_snapshot("finished").unwrap().completed_text(),
            "Already sent."
        );
    }

    #[tokio::test]
    async fn a_peer_restart_releases_drain_without_crediting_an_abandoned_frame() {
        let out = Playout::default();
        out.begin("reply");
        out.start_span("reply", "Not sent.".into());
        out.size_span("reply", 1);
        out.enqueue(wire::ConversationAudioDelta {
            audio: vec![7, 0],
            sample_rate: RATE,
            response_id: "reply".into(),
            sequence: 1,
        })
        .unwrap();
        let _lost = out.frame().unwrap();
        out.sender_aborted();
        tokio::time::timeout(Duration::from_secs(1), out.drained("reply", 1))
            .await
            .unwrap();
        assert_eq!(
            out.clear_and_snapshot("reply").unwrap().completed_text(),
            ""
        );
    }
}
