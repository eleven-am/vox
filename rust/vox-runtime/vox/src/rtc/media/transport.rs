//! Encoding reply audio onto the browser's track and decoding its
//! microphone into conversation audio.

use std::{sync::Arc, time::Duration};

use opus::{Application, Channels, Decoder, Encoder};
use rtc::rtp::{header::Header, packet::Packet};
use tokio::{
    sync::mpsc,
    time::{interval, Instant, MissedTickBehavior},
};
use webrtc::media_stream::{
    track_local::{static_rtp::TrackLocalStaticRTP, TrackLocal},
    track_remote::{TrackRemote, TrackRemoteEvent},
};

use super::{Playout, FRAME, RATE};
use crate::{
    conversation::Error,
    grpc::wire::{self, converse_client_message::Msg as Command},
    rtc::echo::EchoCancellerSession,
};

const LATE_TICK: Duration = Duration::from_millis(40);

/// Sends a 20 ms Opus frame of playout, or silence, every 20 ms, and feeds
/// what was sent to the echo canceller. A tick later than [`LATE_TICK`] is
/// logged at DEBUG.
pub(in crate::rtc) async fn send_audio(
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
        let scheduled = tick.tick().await;
        let lateness = Instant::now().saturating_duration_since(scheduled);
        if lateness > LATE_TICK {
            tracing::debug!(
                late_ms = lateness.as_millis() as u64,
                "RTC audio send tick ran late"
            );
        }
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

/// Decodes the browser's microphone, removes the reply's echo, and appends
/// the audio to the conversation, filling packet gaps with silence.
pub(in crate::rtc) async fn receive_audio(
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
