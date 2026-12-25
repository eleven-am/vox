//! Redaction of credential query parameters from log lines, matching Python
//! Vox's `_redact_query_credentials`.

use std::{borrow::Cow, sync::LazyLock};

use percent_encoding::percent_decode_str;
use regex::{Captures, Regex};

const REDACTED: &str = "[REDACTED]";
const CREDENTIAL_NAMES: [&str; 5] = [
    "ticket",
    "access_token",
    "client_token",
    "media_token",
    "token",
];

static QUERY_PARAMETER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"([?&])([^=&#\s"']+)=([^&#\s"']*)"#).expect("query parameter pattern is valid")
});

/// Replaces the value of every `?name=value` or `&name=value` query parameter
/// whose name, URL-decoded and compared without case, is a credential name.
pub(super) fn redact_query_credentials(line: &str) -> Cow<'_, str> {
    QUERY_PARAMETER.replace_all(line, |parameter: &Captures<'_>| {
        if is_credential(&parameter[2]) {
            format!("{}{}={REDACTED}", &parameter[1], &parameter[2])
        } else {
            parameter[0].to_owned()
        }
    })
}

fn is_credential(name: &str) -> bool {
    let decoded = percent_decode_str(&name.replace('+', " "))
        .decode_utf8_lossy()
        .to_lowercase();
    CREDENTIAL_NAMES.contains(&decoded.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credential_values_are_redacted_and_other_parameters_kept() {
        assert_eq!(
            redact_query_credentials(
                "GET /v1/x?Token=a&keep=b&client%5Ftoken=c&media_token=&ticket+x=d \"/y?access_token=e\""
            ),
            "GET /v1/x?Token=[REDACTED]&keep=b&client%5Ftoken=[REDACTED]&media_token=[REDACTED]&ticket+x=d \"/y?access_token=[REDACTED]\""
        );
    }

    #[test]
    fn lines_without_query_credentials_are_unchanged() {
        let line = "token=a outside a query, ?tokens=b and &note=token";
        assert_eq!(redact_query_credentials(line), line);
    }
}
