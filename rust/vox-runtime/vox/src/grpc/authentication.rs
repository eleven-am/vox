//! The API-key check every gRPC call goes through.

use tonic::Status;

use crate::auth;

/// Accepts a call whose `authorization` bearer token or `x-api-key` header
/// matches `configured`; with no key configured every call is accepted.
/// Fails with `UNAUTHENTICATED` otherwise.
pub(crate) fn authenticate(
    metadata: &tonic::metadata::MetadataMap,
    configured: Option<&str>,
) -> Result<(), Status> {
    let authorization = metadata
        .get("authorization")
        .and_then(|value| value.to_str().ok());
    let api_key = metadata
        .get("x-api-key")
        .and_then(|value| value.to_str().ok());
    if auth::allowed(configured, authorization, api_key) {
        return Ok(());
    }
    Err(Status::unauthenticated("missing or invalid API key"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tonic::metadata::MetadataMap;

    #[test]
    fn bearer_has_precedence_and_matches_existing_normalization() {
        let mut metadata = MetadataMap::new();
        metadata.insert("x-api-key", "valid".parse().unwrap());
        metadata.insert("authorization", "Bearer invalid".parse().unwrap());
        assert!(authenticate(&metadata, Some("valid")).is_err());
        metadata.insert("authorization", "bEaReR  valid".parse().unwrap());
        assert!(authenticate(&metadata, Some("valid")).is_ok());
        metadata.insert("authorization", "Basic irrelevant".parse().unwrap());
        assert!(authenticate(&metadata, Some("valid")).is_ok());
    }
}
