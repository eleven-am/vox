//! RTC network settings from the `VOX_RTC_*` variables.

use std::io;

use vox::rtc::{Ice, Settings, TurnAuth};

use super::Environment;

/// Reads the UDP bind address (default `0.0.0.0:0`), the STUN and TURN
/// servers and their credentials, and the negotiation trace switch.
///
/// URL lists are comma-separated. TURN credentials are signed with
/// `VOX_RTC_TURN_SECRET` and live for `VOX_RTC_TURN_CREDENTIAL_TTL_SECONDS`
/// (default an hour) or until the caller's session ends. Fails for an
/// unparsable bind address, a TTL that is not a positive integer, TURN URLs
/// without a secret, or the retired static `VOX_RTC_TURN_USERNAME` and
/// `VOX_RTC_TURN_CREDENTIAL`.
pub(super) fn settings(environment: &Environment) -> io::Result<Settings> {
    environment
        .reject_retired(
            &["VOX_RTC_TURN_USERNAME", "VOX_RTC_TURN_CREDENTIAL"],
            "Vox signs each caller's TURN credential with VOX_RTC_TURN_SECRET",
        )
        .map_err(io::Error::other)?;
    let udp = environment
        .unicode("VOX_RTC_UDP_BIND")
        .unwrap_or_else(|| "0.0.0.0:0".into())
        .parse()
        .map_err(|_| io::Error::other("Invalid VOX_RTC_UDP_BIND"))?;
    Ok(Settings {
        udp,
        ice: ice(environment)?,
        trace_negotiation: environment.flag("VOX_RTC_TRACE_NEGOTIATION"),
    })
}

fn ice(environment: &Environment) -> io::Result<Ice> {
    let auth = nonempty(environment, "VOX_RTC_TURN_SECRET")
        .map(|secret| {
            let ttl = nonempty(environment, "VOX_RTC_TURN_CREDENTIAL_TTL_SECONDS")
                .unwrap_or_else(|| "3600".into())
                .parse::<u64>()
                .ok()
                .filter(|ttl| *ttl > 0)
                .ok_or_else(|| io::Error::other("Invalid TURN credential TTL"))?;
            Ok::<_, io::Error>(TurnAuth { secret, ttl })
        })
        .transpose()?;
    let ice = Ice {
        stun: url_list(environment, "VOX_RTC_STUN_URLS").unwrap_or_default(),
        turn: url_list(environment, "VOX_RTC_TURN_URLS").unwrap_or_default(),
        server_stun: url_list(environment, "VOX_RTC_SERVER_STUN_URLS"),
        server_turn: url_list(environment, "VOX_RTC_SERVER_TURN_URLS"),
        auth,
    };
    ice.check()?;
    Ok(ice)
}

fn url_list(environment: &Environment, name: &str) -> Option<Vec<String>> {
    environment.unicode(name).map(|value| {
        value
            .split(',')
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .map(str::to_owned)
            .collect()
    })
}

fn nonempty(environment: &Environment, name: &str) -> Option<String> {
    environment
        .unicode(name)
        .filter(|value| !value.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_bind_any_port_without_ice_servers() {
        let settings = settings(&Environment::from_pairs([])).unwrap();
        assert_eq!(
            settings.udp,
            "0.0.0.0:0".parse::<std::net::SocketAddr>().unwrap()
        );
        assert!(settings.ice.stun.is_empty() && settings.ice.server_turn.is_none());
        assert!(settings.ice.auth.is_none());
        assert!(!settings.trace_negotiation);
    }

    #[test]
    fn url_lists_drop_blanks_and_an_empty_server_list_is_kept() {
        let settings = settings(&Environment::from_pairs([
            ("VOX_RTC_STUN_URLS", " stun:a , ,stun:b"),
            ("VOX_RTC_SERVER_TURN_URLS", ""),
            ("VOX_RTC_TURN_SECRET", "secret"),
            ("VOX_RTC_TRACE_NEGOTIATION", "1"),
        ]))
        .unwrap();
        assert_eq!(settings.ice.stun, ["stun:a", "stun:b"]);
        assert_eq!(settings.ice.server_turn, Some(Vec::new()));
        assert!(matches!(
            settings.ice.auth,
            Some(TurnAuth { ref secret, .. }) if secret == "secret"
        ));
        assert!(settings.trace_negotiation);
    }

    #[test]
    fn the_retired_static_turn_credentials_are_refused() {
        for name in ["VOX_RTC_TURN_USERNAME", "VOX_RTC_TURN_CREDENTIAL"] {
            let error = settings(&Environment::from_pairs([
                (name, "static"),
                ("VOX_RTC_TURN_SECRET", "s"),
            ]))
            .err()
            .unwrap();
            assert_eq!(
                error.to_string(),
                format!("{name} is retired; Vox signs each caller's TURN credential with VOX_RTC_TURN_SECRET")
            );
        }
        assert!(settings(&Environment::from_pairs([("VOX_RTC_TURN_USERNAME", " ")])).is_ok());
    }

    #[test]
    fn turn_urls_without_a_secret_are_rejected_before_serving() {
        for urls in ["VOX_RTC_TURN_URLS", "VOX_RTC_SERVER_TURN_URLS"] {
            let error = settings(&Environment::from_pairs([(urls, "turn:relay")]))
                .err()
                .unwrap();
            assert_eq!(error.to_string(), "TURN URLs require VOX_RTC_TURN_SECRET");
        }
        let shared = settings(&Environment::from_pairs([
            ("VOX_RTC_TURN_URLS", "turn:relay"),
            ("VOX_RTC_TURN_SECRET", "s"),
        ]))
        .unwrap();
        assert_eq!(shared.ice.turn, ["turn:relay"]);
    }

    #[test]
    fn shared_secrets_need_a_positive_ttl_and_binds_must_parse() {
        let shared = settings(&Environment::from_pairs([("VOX_RTC_TURN_SECRET", "s")])).unwrap();
        assert!(matches!(shared.ice.auth, Some(TurnAuth { ttl: 3600, .. })));
        for ttl in ["0", "soon"] {
            let error = settings(&Environment::from_pairs([
                ("VOX_RTC_TURN_SECRET", "s"),
                ("VOX_RTC_TURN_CREDENTIAL_TTL_SECONDS", ttl),
            ]))
            .err()
            .unwrap();
            assert_eq!(error.to_string(), "Invalid TURN credential TTL");
        }
        let error = settings(&Environment::from_pairs([("VOX_RTC_UDP_BIND", "nowhere")]))
            .err()
            .unwrap();
        assert_eq!(error.to_string(), "Invalid VOX_RTC_UDP_BIND");
    }
}
