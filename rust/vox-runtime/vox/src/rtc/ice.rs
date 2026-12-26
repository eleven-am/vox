//! STUN and TURN servers for browsers and server peers, with TURN
//! credentials issued per caller.

use base64::{engine::general_purpose::STANDARD, Engine};
use hmac::{Hmac, Mac};
use sha1::Sha1;

use crate::{access::Owner, conversation::Error, grpc::wire};

const TURN_CREDENTIAL_TTL_SECONDS: u64 = 24 * 60 * 60;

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
    /// How TURN credentials are signed; required for TURN URLs.
    pub auth: Option<TurnAuth>,
}

/// Time-limited TURN credentials signed with a secret shared with the TURN
/// server. Each belongs to the caller it was issued to: its username is
/// `<expiry>:<subject>`.
pub struct TurnAuth {
    /// The shared signing secret.
    pub secret: String,
}

impl TurnAuth {
    /// The username and credential for `owner`, valid for 24 hours from `now`.
    fn credential(&self, now: u64, owner: &Owner) -> Result<(String, String), Error> {
        let expiry = now.saturating_add(TURN_CREDENTIAL_TTL_SECONDS);
        let username = format!("{expiry}:{}", owner.subject);
        let mut mac = Hmac::<Sha1>::new_from_slice(self.secret.as_bytes())
            .map_err(|_| Error::Internal("invalid TURN credential configuration".into()))?;
        mac.update(username.as_bytes());
        let credential = STANDARD.encode(mac.finalize().into_bytes());
        Ok((username, credential))
    }
}

impl Ice {
    /// Checks that every configured TURN URL has a secret to sign credentials.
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
                "TURN URLs require VOX_RTC_TURN_SECRET",
            ));
        }
        Ok(())
    }

    /// The ICE servers for the browser, with TURN credentials for `owner`
    /// valid at `now`.
    pub(super) fn browser(
        &self,
        now: u64,
        owner: &Owner,
    ) -> Result<Vec<wire::RtcIceServer>, Error> {
        self.servers(now, owner, &self.stun, &self.turn)
    }

    /// The ICE servers for the server peer of `owner`'s session, which
    /// default to the browser's.
    pub(super) fn server(&self, now: u64, owner: &Owner) -> Result<Vec<wire::RtcIceServer>, Error> {
        self.servers(
            now,
            owner,
            self.server_stun.as_deref().unwrap_or(&self.stun),
            self.server_turn.as_deref().unwrap_or(&self.turn),
        )
    }

    fn servers(
        &self,
        now: u64,
        owner: &Owner,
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
            let auth = self
                .auth
                .as_ref()
                .ok_or_else(|| Error::Internal("TURN credentials are not configured".into()))?;
            let (username, credential) = auth.credential(now, owner)?;
            servers.push(wire::RtcIceServer {
                urls: turn.to_vec(),
                username,
                credential,
            });
        }
        Ok(servers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: &str = "shared-secret";

    fn ice() -> Ice {
        Ice {
            turn: vec!["turn:relay".into()],
            auth: Some(TurnAuth {
                secret: SECRET.into(),
            }),
            ..Ice::default()
        }
    }

    fn owner(subject: &str) -> Owner {
        Owner {
            subject: subject.into(),
        }
    }

    fn turn_username(ice: &Ice, now: u64, owner: &Owner) -> String {
        ice.browser(now, owner).unwrap().remove(0).username
    }

    #[test]
    fn the_username_carries_the_24_hour_expiry_and_the_subject() {
        let username = turn_username(&ice(), 1000, &owner("user_7"));
        assert_eq!(username, "87400:user_7");
    }

    #[test]
    fn the_credential_is_the_shared_secret_signature_of_the_username() {
        let server = ice().browser(1000, &owner("user_7")).unwrap().remove(0);
        let mut mac = Hmac::<Sha1>::new_from_slice(SECRET.as_bytes()).unwrap();
        mac.update(server.username.as_bytes());
        assert_eq!(
            server.credential,
            STANDARD.encode(mac.finalize().into_bytes())
        );
    }

    #[test]
    fn each_caller_gets_its_own_login() {
        let first = ice().browser(1000, &owner("alice")).unwrap().remove(0);
        let second = ice().browser(1000, &owner("bob")).unwrap().remove(0);
        assert_ne!(first.username, second.username);
        assert_ne!(first.credential, second.credential);
    }

    #[test]
    fn turn_urls_without_a_secret_are_rejected() {
        let ice = Ice {
            turn: vec!["turn:relay".into()],
            ..Ice::default()
        };
        assert!(ice.check().is_err());
        assert!(ice.browser(0, &owner("alice")).is_err());
    }
}
