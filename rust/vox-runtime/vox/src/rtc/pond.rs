//! The PondSocket transport of RTC and PCM conversation control.

mod active;
mod calls;
mod channels;
mod socket;
mod socket_owner;

#[cfg(test)]
mod tests;

use std::{io, sync::Arc, time::Duration};

use axum::{
    extract::{DefaultBodyLimit, Extension, FromRef, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;

use self::{
    active::RtcCalls,
    calls::Calls,
    channels::{Join, Leave, Receive, Routes},
    socket::Socket,
};
use super::Rtc;
use crate::{
    access::{Access, Principal},
    conversation::Error,
    http::guard,
};

const SEND_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone)]
pub(super) struct App {
    rtc: Arc<Rtc>,
    socket: Socket,
}

impl FromRef<App> for Socket {
    fn from_ref(app: &App) -> Self {
        app.socket.clone()
    }
}

/// Creates sessions and upgrades the authenticated caller's control socket.
pub(super) async fn router(rtc: Arc<Rtc>, access: Access) -> io::Result<Router> {
    let socket = Socket::new().await?;
    for (path, media) in [
        ("/rtc/:session_id", true),
        ("/conversation/:session_id", false),
    ] {
        let routes = Arc::new(Routes {
            rtc: rtc.clone(),
            media,
            calls: Calls::default(),
            rtc_calls: RtcCalls::default(),
        });
        let lobby = socket
            .endpoint
            .create_channel(path, Join(routes.clone()))
            .await
            .map_err(pond_error)?;
        lobby.on_message("*", Receive(routes.clone())).await;
        lobby.on_leave(Leave(routes)).await;
    }
    Ok(guard(routes(), access).with_state(App { rtc, socket }))
}

pub(super) fn routes() -> Router<App> {
    Router::new()
        .route(
            "/v1/rtc/sessions",
            post(create).layer(DefaultBodyLimit::max(4096)),
        )
        .route("/v1/socket", get(socket::upgrade))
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
    let session = match app.rtc.registry.create(
        super::Control::PondSocket,
        body.and_then(|body| body.browser_events),
        &principal.owner(),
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
        "session_id": session.session_id,
        "expires_at": session.expires_at,
        "attach_ttl_seconds": session.attach_ttl_seconds,
        "ice_servers": ice_servers,
    }))
    .into_response()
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
