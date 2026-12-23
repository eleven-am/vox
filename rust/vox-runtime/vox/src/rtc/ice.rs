use std::env;

use base64::{engine::general_purpose::STANDARD, Engine};
use hmac::{Hmac, Mac};
use sha1::Sha1;

use crate::{conversation::Error, grpc::wire};

#[derive(Default)]
/// The STUN and TURN servers given to browsers and used by the server peer.
pub(super) struct Ice {
    stun: Vec<String>,
    turn: Vec<String>,
    server_stun: Option<Vec<String>>,
    server_turn: Option<Vec<String>>,
    auth: Option<TurnAuth>,
}

enum TurnAuth {
    Fixed {
        username: String,
        credential: String,
    },
    Shared {
        secret: String,
        ttl: u64,
    },
}

impl Ice {
    /// Reads the `VOX_RTC_*` server and TURN credential settings; TURN URLs
    /// without credentials are rejected.
    pub(super) fn from_env() -> Result<Self, std::io::Error> {
        let stun = optional_urls("VOX_RTC_STUN_URLS").unwrap_or_default();
        let turn = optional_urls("VOX_RTC_TURN_URLS").unwrap_or_default();
        let server_stun = optional_urls("VOX_RTC_SERVER_STUN_URLS");
        let server_turn = optional_urls("VOX_RTC_SERVER_TURN_URLS");
        let auth = match (
            nonempty("VOX_RTC_TURN_USERNAME"),
            nonempty("VOX_RTC_TURN_CREDENTIAL"),
            nonempty("VOX_RTC_TURN_SECRET"),
        ) {
            (Some(username), Some(credential), _) => Some(TurnAuth::Fixed {
                username,
                credential,
            }),
            (_, _, Some(secret)) => {
                let ttl = nonempty("VOX_RTC_TURN_CREDENTIAL_TTL_SECONDS")
                    .unwrap_or_else(|| "3600".into())
                    .parse::<u64>()
                    .ok()
                    .filter(|ttl| *ttl > 0)
                    .ok_or_else(|| std::io::Error::other("Invalid TURN credential TTL"))?;
                Some(TurnAuth::Shared { secret, ttl })
            }
            _ => None,
        };
        if auth.is_none()
            && (!turn.is_empty() || server_turn.as_ref().is_some_and(|urls| !urls.is_empty()))
        {
            return Err(std::io::Error::other(
                "TURN URLs require static credentials or VOX_RTC_TURN_SECRET",
            ));
        }
        Ok(Self {
            stun,
            turn,
            server_stun,
            server_turn,
            auth,
        })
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

fn optional_urls(name: &str) -> Option<Vec<String>> {
    env::var(name).ok().map(|value| {
        value
            .split(',')
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .map(str::to_owned)
            .collect()
    })
}

fn nonempty(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.trim().is_empty())
}
