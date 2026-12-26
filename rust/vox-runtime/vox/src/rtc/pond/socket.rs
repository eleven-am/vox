//! Admitting the caller and negotiating the application subprotocol for a PondSocket upgrade.

use std::{io, sync::Arc};

use axum::{
    extract::{Extension, State, WebSocketUpgrade},
    http::StatusCode,
    response::Response,
};
use pondsocket::{ConnectionContext, ConnectionHandler, Endpoint, Options, PondSocket};
use pondsocket_axum::{configure_websocket_upgrade, handle_socket_with_permit};

use super::{api_error, pond_error, socket_owner};
use crate::access::Principal;

const PROTOCOL: &str = "vox.v1";
const ISIS_SOCKET_PREFIX: &[u8] = b"isis.socket.";

#[derive(Clone)]
pub(super) struct Socket {
    pub(super) endpoint: Arc<Endpoint>,
    pond: Arc<PondSocket>,
}

impl Socket {
    /// Starts the PondSocket endpoint.
    pub(super) async fn new() -> io::Result<Self> {
        let pond = PondSocket::new(
            Options {
                max_connections: 64,
                max_message_size: 256 * 1024,
                ..Default::default()
            },
            None,
        );
        let endpoint = pond
            .create_endpoint("/", OwnedConnection)
            .await
            .map_err(pond_error)?;
        Ok(Self { endpoint, pond })
    }
}

/// Opens an authorized caller's control connection.
pub(super) async fn upgrade(
    State(socket): State<Socket>,
    Extension(principal): Extension<Principal>,
    websocket: WebSocketUpgrade,
) -> Response {
    if websocket.requested_protocols().any(|entry| {
        entry
            .as_bytes()
            .get(..ISIS_SOCKET_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(ISIS_SOCKET_PREFIX))
    }) {
        return api_error(StatusCode::BAD_REQUEST, "ISIS socket protocol reached Vox");
    }
    let websocket = websocket.protocols([PROTOCOL]);
    if websocket.selected_protocol().is_none() {
        return api_error(StatusCode::BAD_REQUEST, "WebSocket must offer vox.v1");
    }
    let (websocket, permit) = match configure_websocket_upgrade(websocket, &socket.endpoint) {
        Ok(configured) => configured,
        Err(_) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "Too many control connections",
            )
        }
    };
    let owner = principal.owner();
    websocket.on_upgrade(move |websocket| {
        handle_socket_with_permit(
            socket.pond,
            websocket,
            socket_owner::request_parts(&owner),
            permit,
        )
    })
}

struct OwnedConnection;

#[async_trait::async_trait]
impl ConnectionHandler for OwnedConnection {
    async fn call(&self, ctx: &mut ConnectionContext) -> pondsocket::Result<()> {
        match socket_owner::assigns(&ctx.request.headers) {
            Some(assigns) => ctx.accept(assigns).map(drop),
            None => ctx.decline(401, "Socket has no owner"),
        }
    }
}
