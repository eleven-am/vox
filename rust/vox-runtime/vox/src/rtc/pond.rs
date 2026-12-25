//! The PondSocket transport of RTC and PCM conversation control: the HTTP
//! bootstrap, the ticketed WebSocket upgrade and the two session channels.

mod channels;
mod socket_owner;

use std::{collections::HashMap, io, sync::Arc, time::Duration};

use axum::{
    extract::{DefaultBodyLimit, Extension, Query, State, WebSocketUpgrade},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use pondsocket::{ConnectionContext, ConnectionHandler, Endpoint, Options, PondSocket};
use pondsocket_axum::{configure_websocket_upgrade, handle_socket_with_permit};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::Mutex;

use self::channels::{Join, Leave, Receive, Routes};
use super::{Control, Rtc};
use crate::{
    access::{Access, Principal, TicketsFull},
    conversation::Error,
    http::guard,
};

const SEND_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone)]
struct App {
    rtc: Arc<Rtc>,
    endpoint: Arc<Endpoint>,
    pond: Arc<PondSocket>,
    access: Access,
}

/// The PondSocket routes, admitting callers through `access`:
/// `POST /v1/rtc/sessions` creates an RTC session for the caller and a
/// ticket, and `GET /v1/socket?ticket=…` upgrades to the socket carrying the
/// `/rtc/:id` and `/conversation/:id` channels.
pub(super) async fn router(rtc: Arc<Rtc>, access: Access) -> io::Result<Router> {
    let pond = PondSocket::new(
        Options {
            max_connections: 64,
            max_message_size: 256 * 1024,
            ..Default::default()
        },
        None,
    );
    let endpoint = pond
        .create_endpoint("/", TicketedUpgrade)
        .await
        .map_err(pond_error)?;
    for (path, media) in [
        ("/rtc/:session_id", true),
        ("/conversation/:session_id", false),
    ] {
        let routes = Arc::new(Routes {
            rtc: rtc.clone(),
            media,
            calls: Mutex::new(HashMap::new()),
        });
        let lobby = endpoint
            .create_channel(path, Join(routes.clone()))
            .await
            .map_err(pond_error)?;
        lobby.on_message("*", Receive(routes.clone())).await;
        lobby.on_leave(Leave(routes)).await;
    }
    let app = App {
        rtc,
        endpoint,
        pond,
        access: access.clone(),
    };
    Ok(guard(routes(), access).with_state(app))
}

fn routes() -> Router<App> {
    Router::new()
        .route(
            "/v1/rtc/sessions",
            post(create).layer(DefaultBodyLimit::max(4096)),
        )
        .route("/v1/socket", get(upgrade))
}

#[derive(Deserialize)]
struct BootstrapRequest {
    browser_events: Option<bool>,
}

#[derive(Deserialize)]
struct SocketQuery {
    ticket: Option<String>,
}

async fn create(
    State(app): State<App>,
    Extension(principal): Extension<Principal>,
    body: Option<Json<BootstrapRequest>>,
) -> Response {
    let owner = principal.owner();
    let ticket = match app.access.issue_ticket(owner.clone()) {
        Ok(ticket) => ticket,
        Err(TicketsFull) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "Too many pending socket tickets",
            )
        }
    };
    let session = match app.rtc.registry.create(
        Control::PondSocket,
        body.and_then(|body| body.browser_events),
        &owner,
    ) {
        Ok(session) => session,
        Err(error) => return api_error(http_status(&error), error.message()),
    };
    let ice_servers: Vec<_> = session
        .ice_servers
        .into_iter()
        .map(|ice| {
            if ice.username.is_empty() {
                json!({"urls":ice.urls})
            } else {
                json!({"urls":ice.urls,"username":ice.username,"credential":ice.credential})
            }
        })
        .collect();
    Json(json!({
        "session_id":session.session_id, "expires_at":session.expires_at,
        "attach_ttl_seconds":session.attach_ttl_seconds, "ice_servers":ice_servers,
        "socket_ticket":ticket.value, "socket_ticket_ttl_seconds":ticket.ttl.as_secs(),
    }))
    .into_response()
}

async fn upgrade(
    State(app): State<App>,
    Query(query): Query<SocketQuery>,
    websocket: WebSocketUpgrade,
) -> Response {
    let Some(owner) = query
        .ticket
        .and_then(|ticket| app.access.redeem_ticket(&ticket))
    else {
        return unauthorized();
    };
    let (websocket, permit) = match configure_websocket_upgrade(websocket, &app.endpoint) {
        Ok(configured) => configured,
        Err(_) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "Too many control connections",
            )
        }
    };
    websocket.on_upgrade(move |socket| {
        handle_socket_with_permit(
            app.pond,
            socket,
            socket_owner::request_parts(&owner),
            permit,
        )
    })
}

/// The HTTP status a bootstrap or join failure is reported with.
fn http_status(error: &Error) -> StatusCode {
    match error {
        Error::Invalid(_) => StatusCode::BAD_REQUEST,
        Error::NotFound(_) => StatusCode::NOT_FOUND,
        Error::Conflict(_) => StatusCode::CONFLICT,
        Error::Busy(_) => StatusCode::TOO_MANY_REQUESTS,
        Error::Deadline(_) | Error::Closed(_) | Error::Unavailable(_) | Error::Internal(_) => {
            StatusCode::SERVICE_UNAVAILABLE
        }
    }
}

fn unauthorized() -> Response {
    api_error(StatusCode::UNAUTHORIZED, "missing or invalid socket ticket")
}

fn api_error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"detail":message}))).into_response()
}

fn pond_error(error: pondsocket::PondError) -> io::Error {
    io::Error::other(error.to_string())
}

struct TicketedUpgrade;

#[async_trait::async_trait]
impl ConnectionHandler for TicketedUpgrade {
    async fn call(&self, ctx: &mut ConnectionContext) -> pondsocket::Result<()> {
        match socket_owner::assigns(&ctx.request.headers) {
            Some(assigns) => ctx.accept(assigns).map(drop),
            None => ctx.decline(401, "Socket has no owner"),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::access::testing::declared_routes;

    #[test]
    fn every_route_has_an_access_rule() {
        let declared = declared_routes(&routes());
        assert_eq!(
            declared,
            BTreeSet::from([
                ("POST".to_owned(), "/v1/rtc/sessions".to_owned()),
                ("GET".to_owned(), "/v1/socket".to_owned()),
            ])
        );
        for (method, path) in declared {
            let method = method.parse().unwrap();
            assert!(
                crate::access::http_rule(&method, &path).is_some(),
                "{method} {path} has no access rule"
            );
        }
    }
}
