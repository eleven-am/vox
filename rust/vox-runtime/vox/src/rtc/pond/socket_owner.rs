//! Carrying the owner of a socket from its ticket to the channels it joins.

use std::collections::HashMap;

use pondsocket::Transport;
use pondsocket_axum::RequestParts;
use pondsocket_common::PondAssigns;
use serde_json::{json, Value};

use crate::access::Owner;

const SUBJECT: &str = "subject";

/// The connection request the socket of `owner` presents to PondSocket.
pub(super) fn request_parts(owner: &Owner) -> RequestParts {
    RequestParts {
        path: "/".into(),
        headers: HashMap::from([(SUBJECT.to_owned(), owner.subject.clone())]),
        ..Default::default()
    }
}

/// The assigns every channel join of the connection `headers` came from can
/// read; `None` when the request does not describe an owner.
pub(super) fn assigns(headers: &HashMap<String, String>) -> Option<PondAssigns> {
    let subject = headers.get(SUBJECT)?;
    let mut assigns = PondAssigns::new();
    assigns.insert(SUBJECT.into(), json!(subject));
    Some(assigns)
}

/// The owner of the socket `transport` carries.
pub(super) async fn of(transport: &dyn Transport) -> Option<Owner> {
    let Value::String(subject) = transport.get_assign(SUBJECT).await? else {
        return None;
    };
    Some(Owner { subject })
}

#[cfg(test)]
mod tests {
    use pondsocket::MemoryTransport;

    use super::*;

    #[tokio::test]
    async fn the_owner_of_a_socket_survives_the_connection() {
        let owner = Owner {
            subject: "user_7".into(),
        };
        let assigns = assigns(&request_parts(&owner).headers).unwrap();
        let transport = MemoryTransport::new("connection", assigns);
        assert_eq!(of(&transport).await, Some(owner));
    }

    #[tokio::test]
    async fn a_connection_without_an_owner_has_none() {
        assert!(assigns(&HashMap::new()).is_none());
        let transport = MemoryTransport::new("connection", PondAssigns::new());
        assert!(of(&transport).await.is_none());
    }
}
