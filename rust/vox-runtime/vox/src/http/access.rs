//! The HTTP layer that admits every request against its operation capability.

use std::net::{IpAddr, SocketAddr};

use axum::{
    extract::{ConnectInfo, MatchedPath, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::Response,
    Router,
};

use super::ApiError;
use crate::access::{http_rule, Access, Refusal, RefusalKind, Rule};

/// Puts every route of `router` behind `access`: before a route reads its
/// body, the caller must hold a scope that grants its capability, and the admitted
/// [`Principal`](crate::access::Principal) is added to the request. Routes
/// the table marks open or ticketed are not checked here; a route the table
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
    match rule {
        Rule::Requires(capability) => {
            let peer = peer(&request);
            let (mut parts, body) = request.into_parts();
            let principal = access
                .admit(&parts, peer, capability)
                .await
                .map_err(refused)?;
            parts.extensions.insert(principal);
            return Ok(next.run(Request::from_parts(parts, body)).await);
        }
        Rule::Open | Rule::Ticket => {}
    }
    Ok(next.run(request).await)
}

fn route_rule(request: &Request) -> Option<Rule> {
    let route = request.extensions().get::<MatchedPath>()?;
    http_rule(request.method(), route.as_str())
}

fn peer(request: &Request) -> Option<IpAddr> {
    request
        .extensions()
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
