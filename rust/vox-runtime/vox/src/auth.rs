//! API-key checks shared by the HTTP, gRPC and RTC transports.

use subtle::ConstantTimeEq;

/// The configured API key without surrounding whitespace; `None` when it is
/// unset or blank, which leaves the server open.
pub fn configured_key(key: Option<&str>) -> Option<&str> {
    key.and_then(nonempty)
}

/// Checks that voice storage has the API key it requires, since saved voices
/// are never served openly; `key` is the configured key, trimmed or not.
/// `vox serve` calls this while reading its configuration, and the HTTP
/// router calls it again for library callers.
pub fn check_voice_storage_key(key: Option<&str>) -> Result<(), &'static str> {
    configured_key(key)
        .map(drop)
        .ok_or("VOX_API_KEY is required for voice storage")
}

/// The trimmed API key that voice management requires. Fails when no
/// nonblank key is configured, since saved voices are never served openly.
pub(crate) fn voice_access_key(key: Option<&str>) -> Result<&str, &'static str> {
    configured_key(key).ok_or("Voice management requires VOX_API_KEY")
}

/// Whether an HTTP request may proceed under `key`: it must present the key
/// as a bearer token, an `x-api-key` header, or, when it sends neither, an
/// `api_key` query parameter. Every request is allowed when `key` is `None`.
pub(crate) fn allowed_http(
    key: Option<&str>,
    headers: &axum::http::HeaderMap,
    uri: &axum::http::Uri,
) -> bool {
    let authorization = headers
        .get("authorization")
        .and_then(|value| value.to_str().ok());
    let header_key = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok());
    if key.is_none()
        || authorization.and_then(bearer_token).is_some()
        || header_key.is_some_and(|value| !value.is_empty())
    {
        return allowed(key, authorization, header_key);
    }
    let query =
        axum::extract::Query::<std::collections::HashMap<String, String>>::try_from_uri(uri).ok();
    allowed(
        key,
        None,
        query
            .as_ref()
            .and_then(|query| query.get("api_key"))
            .map(String::as_str),
    )
}

/// Whether a bearer `authorization` value or a plain `api_key` matches `key`,
/// compared in constant time; the bearer token is tried first. Every request
/// is allowed when `key` is `None`.
pub(crate) fn allowed(
    key: Option<&str>,
    authorization: Option<&str>,
    api_key: Option<&str>,
) -> bool {
    let Some(key) = key else {
        return true;
    };
    authorization
        .and_then(bearer_token)
        .or_else(|| api_key.and_then(nonempty))
        .is_some_and(|supplied| bool::from(supplied.as_bytes().ct_eq(key.as_bytes())))
}

fn bearer_token(raw: &str) -> Option<&str> {
    let raw = raw.trim();
    let prefix = raw.get(..7)?;
    if !prefix.eq_ignore_ascii_case("bearer ") {
        return None;
    }
    nonempty(&raw[7..])
}

fn nonempty(raw: &str) -> Option<&str> {
    let normalized = raw.trim();
    (!normalized.is_empty()).then_some(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configured_keys_are_trimmed_and_blank_keys_leave_the_server_open() {
        assert_eq!(configured_key(None), None);
        assert_eq!(configured_key(Some(" \t ")), None);
        assert_eq!(configured_key(Some(" key ")), Some("key"));
        assert!(check_voice_storage_key(Some(" ")).is_err());
        assert!(check_voice_storage_key(Some("key")).is_ok());
    }

    #[test]
    fn voice_management_requires_a_nonblank_configured_key() {
        assert!(voice_access_key(None).is_err());
        assert!(voice_access_key(Some("")).is_err());
        assert!(voice_access_key(Some(" \t ")).is_err());
        assert_eq!(voice_access_key(Some(" key ")), Ok("key"));
    }
}
