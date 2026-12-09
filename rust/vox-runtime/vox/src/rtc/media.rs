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
use tonic::Status;
use webrtc::media_stream::{
    track_local::{static_rtp::TrackLocalStaticRTP, TrackLocal},
    track_remote::{TrackRemote, TrackRemoteEvent},
};

use super::echo::EchoCancellerSession;
use crate::{
    conversation::OutputPlayout,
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
    response: Option<String>,
    suspended: Option<u64>,
    frames: VecDeque<i16>,
    sequence: u32,
    awaiting_send: bool,
}

impl Playout {
    pub(super) fn enqueue(&self, audio: wire::ConversationAudioDelta) -> Result<(), Status> {
        if audio.sample_rate != RATE || audio.audio.len() % 2 != 0 {
            return Err(Status::invalid_argument(
                "RTC playout requires 48 kHz mono PCM",
            ));
        }
        let samples = audio
            .audio
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]));
        let mut queue = self
            .state
            .lock()
            .map_err(|_| Status::internal("RTC playout unavailable"))?;
        if queue.response.as_deref() != Some(audio.response_id.as_str()) {
            return Ok(());
        }
        if samples.len() > MAX_SAMPLES - queue.frames.len() {
            return Err(Status::resource_exhausted("RTC playout queue is full"));
        }
        queue.frames.extend(samples);
        queue.sequence = queue.sequence.max(audio.sequence);
        Ok(())
    }

    pub(super) fn begin(&self, response: &str) {
        if let Ok(mut queue) = self.state.lock() {
            queue.response = Some(response.to_owned());
            queue.frames.clear();
            queue.suspended = None;
            queue.sequence = 0;
            queue.awaiting_send = false;
            self.changed.notify_one();
        }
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

    pub(super) fn clear(&self, response: &str) {
        if let Ok(mut queue) = self.state.lock() {
            if queue.response.as_deref() == Some(response) {
                queue.response = None;
                queue.frames.clear();
                queue.suspended = None;
            }
        }
    }

    fn frame(&self) -> Result<[i16; FRAME], Status> {
        let mut frame = [0; FRAME];
        let mut queue = self
            .state
            .lock()
            .map_err(|_| Status::internal("RTC playout unavailable"))?;
        if queue.suspended.is_none() {
            queue.awaiting_send = !queue.frames.is_empty() || queue.awaiting_send;
            for sample in &mut frame {
                let Some(next) = queue.frames.pop_front() else {
                    break;
                };
                *sample = next;
            }
        }
        Ok(frame)
    }

    fn sent(&self) -> Result<(), Status> {
        let mut queue = self
            .state
            .lock()
            .map_err(|_| Status::internal("RTC playout unavailable"))?;
        queue.awaiting_send = false;
        self.changed.notify_one();
        Ok(())
    }
}

#[async_trait::async_trait]
impl OutputPlayout for Playout {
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
) -> Result<(), Status> {
    let mut encoder = Encoder::new(RATE, Channels::Mono, Application::Voip).map_err(codec_error)?;
    let mut tick = interval(Duration::from_millis(20));
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut sequence = 0u16;
    let mut timestamp = 0u32;
    loop {
        tick.tick().await;
        let frame = playout.frame()?;
        let payload = encoder.encode_vec(&frame, 1275).map_err(codec_error)?;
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
            .map_err(|_| Status::deadline_exceeded("RTC audio sender stalled"))?
            .map_err(|_| Status::unavailable("RTC audio sender closed"))?;
        echo.remember_playout(&frame)?;
        playout.sent()?;
        sequence = sequence.wrapping_add(1);
        timestamp = timestamp.wrapping_add(FRAME as u32);
    }
}

pub(super) async fn receive_audio(
    track: Arc<dyn TrackRemote>,
    input: mpsc::Sender<Command>,
    echo: Arc<EchoCancellerSession>,
) -> Result<(), Status> {
    let mut decoder = Decoder::new(RATE, Channels::Mono).map_err(codec_error)?;
    let mut samples = [0i16; 5760];
    let mut next_timestamp = None;
    while let Some(event) = track.poll().await {
        let packet = match event {
            TrackRemoteEvent::OnRtpPacket(packet) => packet,
            TrackRemoteEvent::OnEnded | TrackRemoteEvent::OnError => {
                return Err(Status::unavailable("RTC microphone track ended"));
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
    Err(Status::unavailable("RTC microphone track closed"))
}

async fn append_pcm(input: &mpsc::Sender<Command>, pcm16: Vec<u8>) -> Result<(), Status> {
    tokio::time::timeout(
        Duration::from_secs(2),
        input.send(Command::AudioAppend(wire::ConversationAudioAppend {
            pcm16,
            sample_rate: RATE,
        })),
    )
    .await
    .map_err(|_| Status::resource_exhausted("RTC microphone queue stalled"))?
    .map_err(|_| Status::cancelled("RTC session ended"))
}

fn codec_error(_: opus::Error) -> Status {
    Status::internal("RTC Opus codec failed")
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
        out.clear("old");
        assert_eq!(out.frame().unwrap()[0], 0);
        out.resume("next", 2);
        assert_eq!(out.frame().unwrap()[0], 7);
        assert_eq!(out.frame().unwrap()[0], 0);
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
        out.clear("cancelled");
        out.enqueue(audio).unwrap();
        assert_eq!(out.frame().unwrap()[0], 0);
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
        assert_eq!(out.frame().unwrap()[0], 7);
        assert!(tokio::time::timeout(Duration::ZERO, drained.as_mut())
            .await
            .is_err());
        out.sent().unwrap();
        tokio::time::timeout(Duration::from_secs(1), drained)
            .await
            .unwrap();
    }
}
