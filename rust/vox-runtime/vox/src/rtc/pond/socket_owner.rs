//! Carrying the owner of a socket from its ticket to the channels it joins.

use std::collections::HashMap;

use pondsocket::Transport;
use pondsocket_axum::RequestParts;
use pondsocket_common::PondAssigns;
use serde_json::{json, Value};

use crate::access::{Deadline, Owner};

const SUBJECT: &str = "subject";
const DEADLINE_MILLIS: &str = "deadline_ms";

/// The connection request the socket of `owner` presents to PondSocket.
pub(super) fn request_parts(owner: &Owner) -> RequestParts {
    let mut headers = HashMap::from([(SUBJECT.to_owned(), owner.subject.clone())]);
    if let Some(millis) = owner.deadline.unix_millis() {
        headers.insert(DEADLINE_MILLIS.to_owned(), millis.to_string());
    }
    RequestParts {
        path: "/".into(),
        headers,
        ..Default::default()
    }
}

/// The assigns every channel join of the connection `headers` came from can
/// read; `None` when the request does not describe an owner.
pub(super) fn assigns(headers: &HashMap<String, String>) -> Option<PondAssigns> {
    let subject = headers.get(SUBJECT)?;
    let millis = match headers.get(DEADLINE_MILLIS) {
        Some(text) => Some(text.parse::<u64>().ok()?),
        None => None,
    };
    let mut assigns = PondAssigns::new();
    assigns.insert(SUBJECT.into(), json!(subject));
    assigns.insert(DEADLINE_MILLIS.into(), json!(millis));
    Some(assigns)
}

/// The owner of the socket `transport` carries.
pub(super) async fn of(transport: &dyn Transport) -> Option<Owner> {
    let Value::String(subject) = transport.get_assign(SUBJECT).await? else {
        return None;
    };
    let millis = match transport.get_assign(DEADLINE_MILLIS).await {
        Some(Value::Number(millis)) => Some(millis.as_u64()?),
        Some(Value::Null) | None => None,
        Some(_) => return None,
    };
    Some(Owner {
        subject,
        deadline: Deadline::from_unix_millis(millis),
    })
}

#[cfg(test)]
mod tests {
    use pondsocket::MemoryTransport;

    use super::*;

    #[tokio::test]
    async fn the_owner_of_a_socket_survives_the_connection() {
        for deadline in [None, Some(5_000)] {
            let owner = Owner {
                subject: "user_7".into(),
                deadline: Deadline::from_unix_millis(deadline),
            };
            let assigns = assigns(&request_parts(&owner).headers).unwrap();
            let transport = MemoryTransport::new("connection", assigns);
            assert_eq!(of(&transport).await, Some(owner));
        }
    }

    #[tokio::test]
    async fn a_connection_without_an_owner_has_none() {
        assert!(assigns(&HashMap::new()).is_none());
        let headers = HashMap::from([
            (SUBJECT.to_owned(), "user_7".to_owned()),
            (DEADLINE_MILLIS.to_owned(), "soon".to_owned()),
        ]);
        assert!(assigns(&headers).is_none());
        let transport = MemoryTransport::new("connection", PondAssigns::new());
        assert!(of(&transport).await.is_none());
    }
}

const  PLANTED_FMT_FAILURE : u8=0;
