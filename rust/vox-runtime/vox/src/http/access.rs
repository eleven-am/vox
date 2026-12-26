//! The HTTP layer that admits every request against its operation capability.

use std::net::{IpAddr, SocketAddr};

use axum::{
    extract::{ConnectInfo, MatchedPath, Request, State},
    http::{header, Extensions, StatusCode},
    middleware::{self, Next},
    response::Response,
    Router,
};

use super::{
    policy::{socket_origin_allowed, BrowserOrigins},
    ApiError,
};
use crate::access::{http_rule, Access, Refusal, RefusalKind, Rule};

/// Puts every route of `router` behind `access`: before a route reads its
/// body, the caller must hold a scope that grants its capability, and the admitted
/// [`Principal`](crate::access::Principal) is added to the request. Routes
/// the table marks open are not checked here; a route the table
/// does not list answers `500` rather than run unchecked.
pub(crate) fn guard<S>(router: Router<S>, access: Access) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router.route_layer(middleware::from_fn_with_state(access, admit))
}

async fn admit(
    State(access): State<Access>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let rule = route_rule(&request).ok_or_else(|| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Route has no access rule",
        )
    })?;
    let request = match rule {
        Rule::Requires(capability) => {
            let is_websocket = request
                .headers()
                .get(header::UPGRADE)
                .is_some_and(|value| value.as_bytes().eq_ignore_ascii_case(b"websocket"));
            if is_websocket
                && !socket_origin_allowed(
                    request.headers(),
                    access.public_origin(),
                    request.extensions().get::<BrowserOrigins>(),
                )
            {
                return Err(ApiError::new(
                    StatusCode::FORBIDDEN,
                    "WebSocket origin is not allowed",
                ));
            }
            access
                .admit(request, peer, capability)
                .await
                .map_err(refused)?
        }
        Rule::Open => request,
    };
    Ok(next.run(request).await)
}

fn route_rule(request: &Request) -> Option<Rule> {
    let route = request.extensions().get::<MatchedPath>()?;
    http_rule(request.method(), route.as_str())
}

fn peer(extensions: &Extensions) -> Option<IpAddr> {
    extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connection| connection.0.ip())
}

fn refused(refusal: Refusal) -> ApiError {
    let status = match refusal.kind() {
        RefusalKind::Unauthenticated => StatusCode::UNAUTHORIZED,
        RefusalKind::Forbidden => StatusCode::FORBIDDEN,
        RefusalKind::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
    };
    ApiError::new(status, refusal.to_string())
}

#[cfg(test)]
mod tests;
