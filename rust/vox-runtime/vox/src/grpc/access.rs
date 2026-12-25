//! The gRPC layer that admits every call against the scope table.

use std::{
    convert::Infallible,
    future::Future,
    mem,
    pin::Pin,
    task::{Context, Poll},
};

use axum::http::{Request, Response};
use tonic::{body::Body, transport::server::TcpConnectInfo, Status};
use tower::{Layer, Service};

use super::closing::Closing;
use crate::access::{grpc_rule, Access, Deadline, Owner, Principal, Refusal, RefusalKind, Rule};

/// The layer that refuses a call before its service reads the request body
/// unless the caller holds the scope the table gives its method. An admitted
/// call carries a [`Principal`] in its extensions, and its response stream
/// ends `UNAUTHENTICATED` when the caller's credential expires. A method the
/// table does not list answers `UNIMPLEMENTED` and reaches no service.
#[derive(Clone)]
pub(super) struct AdmitCalls {
    access: Access,
}

impl AdmitCalls {
    /// The layer admitting calls through `access`.
    pub(super) fn new(access: Access) -> Self {
        Self { access }
    }
}

impl<S> Layer<S> for AdmitCalls {
    type Service = Admit<S>;

    fn layer(&self, inner: S) -> Admit<S> {
        Admit {
            access: self.access.clone(),
            inner,
        }
    }
}

/// The service [`AdmitCalls`] builds around the services it protects.
#[derive(Clone)]
pub(super) struct Admit<S> {
    access: Access,
    inner: S,
}

impl<S> Service<Request<Body>> for Admit<S>
where
    S: Service<Request<Body>, Response = Response<Body>, Error = Infallible>
        + Clone
        + Send
        + 'static,
    S::Future: Send + 'static,
{
    type Response = Response<Body>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Response<Body>, Infallible>> + Send>>;

    fn poll_ready(&mut self, context: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        self.inner.poll_ready(context)
    }

    fn call(&mut self, mut request: Request<Body>) -> Self::Future {
        let ready = self.inner.clone();
        let mut inner = mem::replace(&mut self.inner, ready);
        let access = self.access.clone();
        Box::pin(async move {
            match admit(&access, &mut request).await {
                Ok(deadline) => {
                    let response = inner.call(request).await?;
                    Ok(response.map(|body| Body::new(Closing::until(body, deadline))))
                }
                Err(status) => Ok(status.into_http()),
            }
        })
    }
}

async fn admit(access: &Access, request: &mut Request<Body>) -> Result<Deadline, Status> {
    let rule = grpc_rule(request.uri().path())
        .ok_or_else(|| Status::unimplemented("Unknown gRPC method"))?;
    let scope = match rule {
        Rule::Open => return Ok(Deadline::unbounded()),
        Rule::Scope(scope) => scope,
        Rule::Ticket => return Err(Status::internal("Method has no gRPC access rule")),
    };
    let peer = request
        .extensions()
        .get::<TcpConnectInfo>()
        .and_then(TcpConnectInfo::remote_addr)
        .map(|address| address.ip());
    let principal = access
        .admit(request.headers(), peer, scope)
        .await
        .map_err(refused)?;
    let deadline = principal.deadline;
    request.extensions_mut().insert(principal);
    Ok(deadline)
}

fn refused(refusal: Refusal) -> Status {
    let message = refusal.to_string();
    match refusal.kind() {
        RefusalKind::Unauthenticated => Status::unauthenticated(message),
        RefusalKind::Forbidden => Status::permission_denied(message),
        RefusalKind::Unavailable => Status::unavailable(message),
    }
}

/// The caller and deadline the admission layer attached to `request`. Fails
/// with `INTERNAL` for a call that was not admitted through the layer.
pub(crate) fn owner_of<T>(request: &tonic::Request<T>) -> Result<Owner, Status> {
    request
        .extensions()
        .get::<Principal>()
        .map(Principal::owner)
        .ok_or_else(|| Status::internal("Call was not admitted"))
}

#[cfg(test)]
mod tests;
