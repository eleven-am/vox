//! STUN and TURN servers for browsers and server peers, with static or
//! time-limited TURN credentials.

use base64::{engine::general_purpose::STANDARD, Engine};
use hmac::{Hmac, Mac};
use sha1::Sha1;

use crate::{conversation::Error, grpc::wire};

/// The STUN and TURN servers given to browsers and used by the server peer.
#[derive(Default)]
pub struct Ice {
    /// STUN URLs for the browser.
    pub stun: Vec<String>,
    /// TURN URLs for the browser.
    pub turn: Vec<String>,
    /// STUN URLs for the server peer; `None` uses the browser's.
    pub server_stun: Option<Vec<String>>,
    /// TURN URLs for the server peer; `None` uses the browser's.
    pub server_turn: Option<Vec<String>>,
    /// The credentials every TURN URL is used with.
    pub auth: Option<TurnAuth>,
}

/// How TURN credentials are issued.
pub enum TurnAuth {
    /// One username and credential for every client.
    Fixed {
        /// The TURN username.
        username: String,
        /// The TURN credential.
        credential: String,
    },
    /// Time-limited credentials signed with a secret shared with the TURN
    /// server, valid for `ttl` seconds.
    Shared {
        /// The shared signing secret.
        secret: String,
        /// Seconds each issued credential stays valid; positive.
        ttl: u64,
    },
}

impl Ice {
    /// Checks that every configured TURN URL has credentials to go with it.
    /// `vox serve` calls this while reading its configuration, before any
    /// listener binds; [`Rtc::new`](super::Rtc::new) calls it again for
    /// library callers, which can build an `Ice` directly.
    pub fn check(&self) -> Result<(), std::io::Error> {
        if self.auth.is_none()
            && (!self.turn.is_empty()
                || self
                    .server_turn
                    .as_ref()
                    .is_some_and(|urls| !urls.is_empty()))
        {
            return Err(std::io::Error::other(
                "TURN URLs require static credentials or VOX_RTC_TURN_SECRET",
            ));
        }
        Ok(())
    }

    /// The ICE servers for the browser, with TURN credentials valid at `now`.
    pub(super) fn browser(&self, now: u64) -> Result<Vec<wire::RtcIceServer>, Error> {
        self.servers(now, &self.stun, &self.turn)
    }

    /// The ICE servers for the server peer, which default to the browser's.
    pub(super) fn server(&self, now: u64) -> Result<Vec<wire::RtcIceServer>, Error> {
        self.servers(
            now,
            self.server_stun.as_deref().unwrap_or(&self.stun),
            self.server_turn.as_deref().unwrap_or(&self.turn),
        )
    }

    fn servers(
        &self,
        now: u64,
        stun: &[String],
        turn: &[String],
    ) -> Result<Vec<wire::RtcIceServer>, Error> {
        let mut servers = Vec::new();
        if !stun.is_empty() {
            servers.push(wire::RtcIceServer {
                urls: stun.to_vec(),
                ..Default::default()
            });
        }
        if !turn.is_empty() {
            let (username, credential) = match &self.auth {
                Some(TurnAuth::Fixed {
                    username,
                    credential,
                }) => (username.clone(), credential.clone()),
                Some(TurnAuth::Shared { secret, ttl }) => {
                    let username = now.saturating_add(*ttl).to_string();
                    let mut mac =
                        Hmac::<Sha1>::new_from_slice(secret.as_bytes()).map_err(|_| {
                            Error::Internal("invalid TURN credential configuration".into())
                        })?;
                    mac.update(username.as_bytes());
                    let credential = STANDARD.encode(mac.finalize().into_bytes());
                    (username, credential)
                }
                None => {
                    return Err(Error::Internal(
                        "TURN credentials are not configured".into(),
                    ))
                }
            };
            servers.push(wire::RtcIceServer {
                urls: turn.to_vec(),
                username,
                credential,
            });
        }
        Ok(servers)
    }
}
