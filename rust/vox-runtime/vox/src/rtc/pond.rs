//! The PondSocket transport of RTC and PCM conversation control: the HTTP
//! bootstrap, the WebSocket upgrade and the two session channels.

mod channels;

use std::{collections::HashMap, io, sync::Arc, time::Duration};

use axum::{
    extract::{DefaultBodyLimit, State, WebSocketUpgrade},
    http::{HeaderMap, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use pondsocket::{ConnectionContext, ConnectionHandler, Endpoint, Options, PondSocket};
use pondsocket_axum::{configure_websocket_upgrade, handle_socket_with_permit, RequestParts};
use pondsocket_common::PondAssigns;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::Mutex;

use self::channels::{Join, Leave, Receive, Routes};
use super::{Control, Rtc};
use crate::{auth, conversation::Error};

const SEND_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone)]
struct App {
    rtc: Arc<Rtc>,
    endpoint: Arc<Endpoint>,
    pond: Arc<PondSocket>,
    key: Option<Arc<str>>,
}

/// The PondSocket routes: `POST /v1/rtc/sessions` creates an RTC session,
/// and `GET /v1/socket` upgrades to the socket carrying the `/rtc/:id` and
/// `/conversation/:id` channels.
pub(super) async fn router(rtc: Arc<Rtc>, key: Option<String>) -> io::Result<Router> {
    let pond = PondSocket::new(
        Options {
            max_connections: 64,
            max_message_size: 256 * 1024,
            ..Default::default()
        },
        None,
    );
    let endpoint = pond
        .create_endpoint("/", AuthorizedUpgrade)
        .await
        .map_err(pond_error)?;
    let key = key.map(Arc::from);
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
        key,
    };
    Ok(Router::new()
        .route(
            "/v1/rtc/sessions",
            post(create).layer(DefaultBodyLimit::max(4096)),
        )
        .route("/v1/socket", get(upgrade))
        .with_state(app))
}

#[derive(Deserialize)]
struct BootstrapRequest {
    browser_events: Option<bool>,
}

async fn create(
    State(app): State<App>,
    headers: HeaderMap,
    uri: Uri,
    body: Option<Json<BootstrapRequest>>,
) -> Response {
    if !auth::allowed_http(app.key.as_deref(), &headers, &uri) {
        return unauthorized();
    }
    let session = match app.rtc.registry.create(
        Control::PondSocket,
        body.and_then(|body| body.browser_events),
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
    }))
    .into_response()
}

async fn upgrade(
    State(app): State<App>,
    headers: HeaderMap,
    uri: Uri,
    websocket: WebSocketUpgrade,
) -> Response {
    if !auth::allowed_http(app.key.as_deref(), &headers, &uri) {
        return unauthorized();
    }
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
            RequestParts {
                path: "/".into(),
                ..Default::default()
            },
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
    api_error(StatusCode::UNAUTHORIZED, "missing or invalid API key")
}

fn api_error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"detail":message}))).into_response()
}

fn pond_error(error: pondsocket::PondError) -> io::Error {
    io::Error::other(error.to_string())
}

struct AuthorizedUpgrade;

#[async_trait::async_trait]
impl ConnectionHandler for AuthorizedUpgrade {
    async fn call(&self, ctx: &mut ConnectionContext) -> pondsocket::Result<()> {
        ctx.accept(PondAssigns::new())?;
        Ok(())
    }
}
