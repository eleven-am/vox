//! The extractor that turns a socket ticket into the owner it was issued to.

use axum::{
    extract::{FromRef, FromRequestParts, Query},
    http::{request::Parts, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use serde_json::json;

use crate::access::{Access, Owner};

/// The owner of the socket ticket in the `ticket` query parameter. The
/// ticket is spent when the request is extracted, so a request without a
/// valid, unspent, unexpired ticket is refused `401` before anything else
/// about it is read.
pub(super) struct TicketedOwner(pub(super) Owner);

#[derive(Deserialize)]
struct TicketQuery {
    ticket: Option<String>,
}

impl<S> FromRequestParts<S> for TicketedOwner
where
    S: Send + Sync,
    Access: FromRef<S>,
{
    type Rejection = Response;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Response> {
        let Query(query) = Query::<TicketQuery>::from_request_parts(parts, state)
            .await
            .map_err(|_| unauthorized())?;
        Access::from_ref(state)
            .tickets()
            .redeem(&query.ticket.ok_or_else(unauthorized)?)
            .map(Self)
            .ok_or_else(unauthorized)
    }
}

fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({"detail":"missing or invalid socket ticket"})),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
        routing::get,
        Router,
    };
    use tower::ServiceExt;

    use super::*;
    use crate::access::Deadline;

    fn socket_route(access: Access) -> Router {
        Router::new()
            .route(
                "/v1/socket",
                get(|TicketedOwner(owner): TicketedOwner| async move { owner.subject }),
            )
            .with_state(access)
    }

    fn owner(subject: &str) -> Owner {
        Owner {
            subject: subject.into(),
            deadline: Deadline::unbounded(),
        }
    }

    async fn open(app: &Router, query: &str) -> (StatusCode, String) {
        let request = Request::get(format!("/v1/socket{query}"))
            .body(Body::empty())
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&body).into_owned())
    }

    #[tokio::test]
    async fn a_request_without_a_ticket_is_refused() {
        let app = socket_route(Access::open());
        for query in ["", "?ticket=", "?ticket=vxt_unknown", "?other=1"] {
            assert_eq!(
                open(&app, query).await.0,
                StatusCode::UNAUTHORIZED,
                "{query}"
            );
        }
    }

    #[tokio::test]
    async fn a_ticket_opens_the_socket_for_its_owner_once() {
        let access = Access::open();
        let app = socket_route(access.clone());
        let ticket = access.tickets().issue(owner("alice")).unwrap();
        let query = format!("?ticket={}", ticket.value);
        assert_eq!(open(&app, &query).await, (StatusCode::OK, "alice".into()));
        assert_eq!(open(&app, &query).await.0, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test(start_paused = true)]
    async fn an_expired_ticket_is_refused() {
        let access = Access::open();
        let app = socket_route(access.clone());
        let ticket = access.tickets().issue(owner("alice")).unwrap();
        tokio::time::advance(ticket.ttl + std::time::Duration::from_secs(1)).await;
        let query = format!("?ticket={}", ticket.value);
        assert_eq!(open(&app, &query).await.0, StatusCode::UNAUTHORIZED);
    }
}
