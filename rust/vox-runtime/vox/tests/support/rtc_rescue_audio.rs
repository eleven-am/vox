//! Decodes the test peer's assistant track and reports errors to the test.

use opus::{Channels, Decoder};
use std::{sync::Arc, time::Duration};
use tokio::{sync::watch, time::timeout};
use webrtc::media_stream::track_remote::{TrackRemote, TrackRemoteEvent};

const REQUIRED_FRAMES: usize = 10;
const AUDIO_DEADLINE: Duration = Duration::from_secs(3);
const QUIET_WINDOW: Duration = Duration::from_millis(500);

#[derive(Clone, Default)]
pub(super) struct AudioProgress {
    frames: usize,
    failure: Option<String>,
}

pub(super) async fn decode(track: Arc<dyn TrackRemote>, progress: watch::Sender<AudioProgress>) {
    if let Err(error) = decode_packets(track, &progress).await {
        progress.send_modify(|progress| progress.failure = Some(error.to_string()));
    }
}

async fn decode_packets(
    track: Arc<dyn TrackRemote>,
    progress: &watch::Sender<AudioProgress>,
) -> Result<(), opus::Error> {
    let mut decoder = Decoder::new(48_000, Channels::Mono)?;
    let mut samples = [0; 5760];
    while let Some(event) = track.poll().await {
        if let TrackRemoteEvent::OnRtpPacket(packet) = event {
            if decoder.decode(&packet.payload, &mut samples, false)? > 0 {
                progress.send_modify(|progress| progress.frames += 1);
            }
        }
    }
    Ok(())
}

impl AudioProgress {
    fn count(&self, step: &str) -> usize {
        if let Some(error) = &self.failure {
            panic!("Opus decoding failed {step}: {error}");
        }
        self.frames
    }

    pub(super) async fn verify_audio(mut updates: watch::Receiver<Self>, step: &str) {
        let before = updates.borrow_and_update().count(step);
        let advanced = matches!(
            timeout(
                AUDIO_DEADLINE,
                updates.wait_for(|progress| progress.count(step) >= before + REQUIRED_FRAMES),
            )
            .await,
            Ok(Ok(_))
        );
        if !advanced {
            let got = updates.borrow().count(step) - before;
            panic!("decoded audio {step}: got {got} new frames, wanted at least {REQUIRED_FRAMES}");
        }
    }

    pub(super) async fn verify_stopped(mut updates: watch::Receiver<Self>, step: &str) {
        let before = updates.borrow_and_update().count(step);
        let result = timeout(AUDIO_DEADLINE, async {
            while let Ok(Ok(())) = timeout(QUIET_WINDOW, updates.changed()).await {
                updates.borrow_and_update().count(step);
            }
        })
        .await;
        let after = updates.borrow().count(step);
        assert!(result.is_ok(), "decoded audio {step}: got {} frames without a quiet period, wanted 0 during {QUIET_WINDOW:?}", after - before);
    }
}
