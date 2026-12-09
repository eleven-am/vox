use subtle::ConstantTimeEq;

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
