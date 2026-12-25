//! The PondSocket transport of RTC and PCM conversation control: the HTTP
//! bootstrap, the ticketed WebSocket upgrade and the two session channels.

mod bootstrap;
mod calls;
mod channels;
mod socket_owner;
mod ticketed;

#[cfg(test)]
mod tests;

use std::{io, sync::Arc, time::Duration};

use axum::{
    extract::{DefaultBodyLimit, Extension, FromRef, State, WebSocketUpgrade},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use pondsocket::{ConnectionContext, ConnectionHandler, Endpoint, Options, PondSocket};
use pondsocket_axum::{configure_websocket_upgrade, handle_socket_with_permit};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use self::{
    bootstrap::{OpenError, Opened},
    calls::Calls,
    channels::{Join, Leave, Receive, Routes},
    ticketed::TicketedOwner,
};
use super::Rtc;
use crate::{
    access::{Access, Principal, Ticket, TicketsFull},
    conversation::Error,
    http::guard,
};

const SEND_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone)]
pub(super) struct App {
    rtc: Arc<Rtc>,
    endpoint: Arc<Endpoint>,
    pond: Arc<PondSocket>,
    access: Access,
}

impl FromRef<App> for Access {
    fn from_ref(app: &App) -> Self {
        app.access.clone()
    }
}

/// The PondSocket routes, admitting callers through `access`:
/// `POST /v1/rtc/sessions` creates an RTC session for the caller and a
/// ticket, `POST /v1/socket/tickets` issues a ticket alone for a PCM
/// conversation, and `GET /v1/socket?ticket=…` upgrades to the socket
/// carrying the `/rtc/:id` and `/conversation/:id` channels.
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
            calls: Calls::default(),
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

pub(super) fn routes() -> Router<App> {
    Router::new()
        .route(
            "/v1/rtc/sessions",
            post(create).layer(DefaultBodyLimit::max(4096)),
        )
        .route("/v1/socket", get(upgrade))
        .route("/v1/socket/tickets", post(issue_ticket))
}

#[derive(Deserialize)]
struct BootstrapRequest {
    browser_events: Option<bool>,
}

async fn create(
    State(app): State<App>,
    Extension(principal): Extension<Principal>,
    body: Option<Json<BootstrapRequest>>,
) -> Response {
    let opened = match bootstrap::open(
        &app.rtc.registry,
        app.access.tickets(),
        body.and_then(|body| body.browser_events),
        principal.owner(),
    ) {
        Ok(opened) => opened,
        Err(OpenError::Session(error)) => return api_error(http_status(&error), error.message()),
        Err(OpenError::TicketsFull) => return tickets_full(),
    };
    let Opened { session, ticket } = opened;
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
    let mut body = ticket_fields(ticket);
    body.extend([
        ("session_id".into(), json!(session.session_id)),
        ("expires_at".into(), json!(session.expires_at)),
        (
            "attach_ttl_seconds".into(),
            json!(session.attach_ttl_seconds),
        ),
        ("ice_servers".into(), json!(ice_servers)),
    ]);
    Json(body).into_response()
}

/// Issues the caller a socket ticket without an RTC session, so a PCM
/// conversation takes none of the RTC sessions waiting to be attached.
async fn issue_ticket(
    State(access): State<Access>,
    Extension(principal): Extension<Principal>,
) -> Response {
    match access.tickets().issue(principal.owner()) {
        Ok(ticket) => Json(ticket_fields(ticket)).into_response(),
        Err(TicketsFull) => tickets_full(),
    }
}

/// The `socket_ticket` and `socket_ticket_ttl_seconds` fields every response
/// that opens the socket carries.
fn ticket_fields(ticket: Ticket) -> Map<String, Value> {
    Map::from_iter([
        ("socket_ticket".into(), json!(ticket.value)),
        (
            "socket_ticket_ttl_seconds".into(),
            json!(ticket.ttl.as_secs()),
        ),
    ])
}

fn tickets_full() -> Response {
    api_error(
        StatusCode::TOO_MANY_REQUESTS,
        "Too many pending socket tickets",
    )
}

async fn upgrade(
    State(app): State<App>,
    TicketedOwner(owner): TicketedOwner,
    websocket: WebSocketUpgrade,
) -> Response {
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
