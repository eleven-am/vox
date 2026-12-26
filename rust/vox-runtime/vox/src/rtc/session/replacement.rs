//! Keeps the live media and data channel until an in-band replacement is ready.

use std::future::pending;

use crate::{
    conversation::Error,
    grpc::wire,
    rtc::{ControlEvent, Rtc},
};

use super::{
    browser::{Browser, BrowserChannelEvent},
    negotiation::{Connection, ConnectionEvent},
    route::PriorPath,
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
        rtc: &Rtc,
        mut offer: wire::RtcControlOffer,
    ) -> Result<ControlEvent, Error> {
        let generation = offer.generation;
        self.check_replacement(generation)?;
        let mut replacement = Connection::standby();
        let candidates = self.connection.take_candidates(generation);
        replacement.set_candidates(candidates.clone());
        offer.restart = false;
        let answer = match replacement.offer(rtc, offer, &self.owner).await {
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
        self.start_replacement();
        Ok(answer)
    }

    pub(super) fn check_replacement(&self, generation: Option<u64>) -> Result<(), Error> {
        if self.previous.is_some()
            || !self.connection.can_carry_control()
            || generation.is_none()
            || generation <= self.connection.generation()
        {
            return Err(Error::Conflict(
                "RTC restart already in progress or generation is invalid".into(),
            ));
        }
        Ok(())
    }

    /// Restores the retained path on replacement failure, otherwise opens rescue.
    pub(super) async fn current_path_lost(&mut self, reason: &'static str) -> bool {
        if self.previous.is_some() {
            self.rollback_replacement(reason).await;
            return true;
        }
        self.recover_path()
    }

    /// Abandons the replacement and immediately opens socket rescue for a lost old path.
    pub(super) async fn lose_previous_path(&mut self, reason: &'static str) {
        if let Some(prior) = &mut self.previous {
            prior.connection.lose_path();
        }
        self.rollback_replacement(reason).await;
    }

    /// Restores the old peer and enters socket rescue if its path cannot carry control.
    pub(super) async fn rollback_replacement(&mut self, reason: &'static str) {
        let Some(prior) = self.previous.take() else {
            return;
        };
        let mut abandoned = std::mem::replace(&mut self.connection, prior.connection);
        self.browser = prior.browser;
        let prior = if self.connection.can_carry_control() && self.browser.controls_rtc() {
            PriorPath::Usable
        } else {
            PriorPath::Lost
        };
        if let Some(route) = &self.route {
            route.restore_after_replacement(prior);
        }
        let generation = abandoned.generation();
        abandoned.close().await;
        if matches!(prior, PriorPath::Usable) {
            let event = ControlEvent::error(Error::Unavailable(reason.into()), true, generation);
            if self.publish_data(event).await.is_err() {
                self.recover_path();
            }
        }
    }

    /// Retires the old peer and clears its playout before the replacement starts media.
    pub(super) async fn stop_previous_media(&mut self) {
        if let Some(previous) = &mut self.previous {
            self.browser.inherit_pending(&mut previous.browser);
        }
        self.close_previous().await;
        self.playout.sender_aborted();
    }

    /// Closes a retained old peer at handoff or session end.
    pub(super) async fn close_previous(&mut self) {
        if let Some(mut prior) = self.previous.take() {
            prior.connection.close().await;
        }
    }
}
