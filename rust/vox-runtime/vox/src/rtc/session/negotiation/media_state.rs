//! Starts media only once the session adopts the negotiated path.

use std::sync::Arc;

use webrtc::media_stream::track_remote::TrackRemote;

use crate::rtc::media::{self, Playout};

use super::{Connection, Media};

impl Connection {
    pub(in crate::rtc::session) fn activate(&mut self, playout: &Arc<Playout>) {
        self.media = Media::Live;
        self.start_output(playout);
        if let Some(track) = &self.microphone {
            self.start_input(track.clone());
        }
    }

    pub(super) fn start_output(&mut self, playout: &Arc<Playout>) {
        if let Some(peer) = &self.peer {
            self.media_tasks.spawn(media::send_audio(
                playout.clone(),
                peer.output(),
                peer.ssrc,
                peer.payload_type,
                self.echo.clone(),
            ));
        }
    }

    pub(super) fn start_input(&mut self, track: Arc<dyn TrackRemote>) {
        self.media_tasks.spawn(media::receive_audio(
            track,
            self.microphone_sender.clone(),
            self.echo.clone(),
        ));
    }
}
