//! STUN and TURN servers for browsers and server peers, with TURN
//! credentials issued per caller.

use base64::{engine::general_purpose::STANDARD, Engine};
use hmac::{Hmac, Mac};
use sha1::Sha1;

use crate::{access::Owner, conversation::Error, grpc::wire};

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
    /// Seconds each issued credential stays valid; positive.
    pub ttl: u64,
}

impl TurnAuth {
    /// The username and credential of `owner` issued at `now`, valid until
    /// `ttl` seconds later or the end of the owner's deadline, whichever
    /// comes first.
    fn credential(&self, now: u64, owner: &Owner) -> Result<(String, String), Error> {
        let issued_until = now.saturating_add(self.ttl);
        let expiry = owner
            .deadline
            .unix_seconds()
            .map_or(issued_until, |deadline| deadline.min(issued_until));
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
    use crate::access::Deadline;

    const SECRET: &str = "shared-secret";

    fn ice() -> Ice {
        Ice {
            turn: vec!["turn:relay".into()],
            auth: Some(TurnAuth {
                secret: SECRET.into(),
                ttl: 3600,
            }),
            ..Ice::default()
        }
    }

    fn owner(subject: &str, deadline_seconds: Option<u64>) -> Owner {
        Owner {
            subject: subject.into(),
            deadline: Deadline::from_unix_millis(deadline_seconds.map(|seconds| seconds * 1000)),
        }
    }

    fn turn_username(ice: &Ice, now: u64, owner: &Owner) -> String {
        ice.browser(now, owner).unwrap().remove(0).username
    }

    #[test]
    fn the_username_carries_the_expiry_and_the_subject() {
        let username = turn_username(&ice(), 1000, &owner("user_7", None));
        assert_eq!(username, "4600:user_7");
    }

    #[test]
    fn the_credential_ends_with_the_session_deadline_when_that_comes_first() {
        let username = turn_username(&ice(), 1000, &owner("user_7", Some(1500)));
        assert_eq!(username, "1500:user_7");
        let username = turn_username(&ice(), 1000, &owner("user_7", Some(9000)));
        assert_eq!(username, "4600:user_7");
    }

    #[test]
    fn the_credential_is_the_shared_secret_signature_of_the_username() {
        let server = ice()
            .browser(1000, &owner("user_7", None))
            .unwrap()
            .remove(0);
        let mut mac = Hmac::<Sha1>::new_from_slice(SECRET.as_bytes()).unwrap();
        mac.update(server.username.as_bytes());
        assert_eq!(
            server.credential,
            STANDARD.encode(mac.finalize().into_bytes())
        );
    }

    #[test]
    fn each_caller_gets_its_own_login() {
        let first = ice()
            .browser(1000, &owner("alice", None))
            .unwrap()
            .remove(0);
        let second = ice().browser(1000, &owner("bob", None)).unwrap().remove(0);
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
        assert!(ice.browser(0, &owner("alice", None)).is_err());
    }
}
