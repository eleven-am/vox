//! Keeps the live media and data channel until an in-band replacement is ready.

use std::future::pending;

use crate::{conversation::Error, grpc::wire, rtc::ControlEvent};

use super::{
    browser::{Browser, BrowserChannelEvent},
    negotiation::{Connection, ConnectionEvent},
    Session,
};

pub(super) struct Previous {
    pub(super) connection: Connection,
    pub(super) browser: Browser,
}

pub(super) enum PreviousEvent {
    Browser(BrowserChannelEvent),
    Connection(Box<ConnectionEvent>),
}

pub(super) async fn next_previous(
    previous: Option<&mut Previous>,
    accept_audio: bool,
) -> PreviousEvent {
    let Some(previous) = previous else {
        return pending().await;
    };
    tokio::select! {
        Some(event) = previous.browser.next_event() => PreviousEvent::Browser(event),
        event = previous.connection.next_event(accept_audio) => PreviousEvent::Connection(Box::new(event)),
    }
}

impl Session {
    /// Stages a new peer because restarting the old peer would drop its signaling path.
    pub(super) async fn replace_peer(
        &mut self,
        mut offer: wire::RtcControlOffer,
    ) -> Result<ControlEvent, Error> {
        if self.previous.is_some()
            || !self.connection.is_connected()
            || offer.generation.is_none()
            || offer.generation <= self.connection.generation()
        {
            return Err(Error::Conflict(
                "RTC restart already in progress or generation is invalid".into(),
            ));
        }
        let generation = offer.generation;
        let mut replacement = Connection::standby();
        let candidates = self.connection.take_candidates(generation);
        replacement.set_candidates(candidates.clone());
        offer.restart = false;
        let answer = match replacement.offer(&self.rtc, offer, &self.owner).await {
            Ok(answer) => answer,
            Err(error) => {
                self.connection.set_candidates(candidates);
                replacement.close().await;
                return Err(error);
            }
        };
        self.previous = Some(Previous {
            connection: std::mem::replace(&mut self.connection, replacement),
            browser: std::mem::replace(&mut self.browser, Browser::new()),
        });
        if let Some(route) = &self.route {
            route.in_band_restart();
        }
        Ok(answer)
    }

    pub(super) async fn rollback_replacement(&mut self, reason: &'static str) -> Result<(), Error> {
        let Some(prior) = self.previous.take() else {
            return Ok(());
        };
        let mut abandoned = std::mem::replace(&mut self.connection, prior.connection);
        self.browser = prior.browser;
        if let Some(route) = &self.route {
            route.keep_data_channel();
            if !self.connection.is_connected() {
                route.begin_rescue();
            }
        }
        let generation = abandoned.generation();
        abandoned.close().await;
        let event = ControlEvent::error(Error::Unavailable(reason.into()), true, generation);
        self.publish_data(event).await
    }

    pub(super) async fn stop_previous_media(&mut self) {
        self.close_previous().await;
        self.playout.sender_aborted();
    }

    pub(super) async fn close_previous(&mut self) {
        if let Some(mut prior) = self.previous.take() {
            prior.connection.close().await;
        }
    }
}
