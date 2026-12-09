use std::{collections::HashMap, io, sync::Arc, time::Duration};

use axum::{
    extract::{DefaultBodyLimit, Query, State, WebSocketUpgrade},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use pondsocket::{
    channel::{EventHandler, LeaveHandler},
    ConnectionContext, ConnectionHandler, Endpoint, EventContext, JoinContext, JoinHandler,
    LeaveContext, Options, PondSocket,
};
use pondsocket_axum::{configure_websocket_upgrade, handle_socket_with_permit, RequestParts};
use pondsocket_common::PondAssigns;
use serde::Deserialize;
use serde_json::json;
use tokio::{
    sync::{mpsc, Mutex},
    time::timeout,
};
use tonic::{Code, Status};
use tower_http::cors::{AllowOrigin, CorsLayer};

use super::{protocol, Call, Control, ControlCommand, ControlEvent, Rtc};
use crate::auth;

const SEND_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone)]
struct App {
    rtc: Arc<Rtc>,
    endpoint: Arc<Endpoint>,
    pond: Arc<PondSocket>,
    key: Option<Arc<str>>,
}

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
    let router = Router::new()
        .route(
            "/v1/rtc/sessions",
            post(create).layer(DefaultBodyLimit::max(4096)),
        )
        .route("/v1/socket", get(upgrade))
        .with_state(app);
    match cors()? {
        Some(cors) => Ok(router.layer(cors)),
        None => Ok(router),
    }
}

fn cors() -> io::Result<Option<CorsLayer>> {
    let raw = std::env::var("VOX_CORS_ORIGINS").unwrap_or_default();
    let origins = raw
        .split(',')
        .map(str::trim)
        .filter(|origin| !origin.is_empty())
        .map(|origin| origin.parse::<axum::http::HeaderValue>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| io::Error::other("Invalid VOX_CORS_ORIGINS"))?;
    if origins.is_empty() {
        return Ok(None);
    }
    let allowed = if origins.iter().any(|origin| origin == "*") {
        AllowOrigin::any()
    } else {
        AllowOrigin::list(origins)
    };
    Ok(Some(
        CorsLayer::new()
            .allow_origin(allowed)
            .allow_methods([
                axum::http::Method::GET,
                axum::http::Method::POST,
                axum::http::Method::OPTIONS,
            ])
            .allow_headers([
                header::AUTHORIZATION,
                header::CONTENT_TYPE,
                axum::http::HeaderName::from_static("x-api-key"),
                axum::http::HeaderName::from_static("x-request-id"),
            ]),
    ))
}
#[derive(Deserialize)]
struct BootstrapRequest {
    browser_events: Option<bool>,
}

async fn create(
    State(app): State<App>,
    headers: HeaderMap,
    body: Option<Json<BootstrapRequest>>,
) -> Response {
    if !authorized(&app, &headers, None) {
        return api_error(Status::unauthenticated("Missing or invalid API key"));
    }
    let session = match app.rtc.registry.create(
        Control::PondSocket,
        body.and_then(|body| body.browser_events),
    ) {
        Ok(session) => session,
        Err(error) => return api_error(error),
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
    Query(query): Query<HashMap<String, String>>,
    websocket: WebSocketUpgrade,
) -> Response {
    if !authorized(&app, &headers, query.get("api_key").map(String::as_str)) {
        return api_error(Status::unauthenticated("Missing or invalid API key"));
    }
    let (websocket, permit) = match configure_websocket_upgrade(websocket, &app.endpoint) {
        Ok(configured) => configured,
        Err(_) => return api_error(Status::resource_exhausted("Too many control connections")),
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

fn authorized(app: &App, headers: &HeaderMap, query_key: Option<&str>) -> bool {
    let authorization = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok());
    let key = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
        .or(query_key);
    auth::allowed(app.key.as_deref(), authorization, key)
}

fn status(code: Code) -> StatusCode {
    match code {
        Code::Unauthenticated => StatusCode::UNAUTHORIZED,
        Code::NotFound => StatusCode::NOT_FOUND,
        Code::FailedPrecondition | Code::AlreadyExists => StatusCode::CONFLICT,
        Code::ResourceExhausted => StatusCode::TOO_MANY_REQUESTS,
        Code::InvalidArgument => StatusCode::BAD_REQUEST,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    }
}

fn api_error(error: Status) -> Response {
    (
        status(error.code()),
        Json(json!({"detail":error.message()})),
    )
        .into_response()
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

struct Routes {
    rtc: Arc<Rtc>,
    media: bool,
    calls: Mutex<HashMap<String, Attached>>,
}

struct Attached {
    user: String,
    commands: mpsc::Sender<ControlCommand>,
    delivery: Arc<Mutex<()>>,
}

struct Join(Arc<Routes>);
struct Receive(Arc<Routes>);
struct Leave(Arc<Routes>);

#[async_trait::async_trait]
impl JoinHandler for Join {
    async fn call(&self, ctx: &mut JoinContext) -> pondsocket::Result<()> {
        let Some(id) = ctx
            .route
            .param("session_id")
            .filter(|id| id.len() <= 128)
            .map(str::to_owned)
        else {
            return ctx.decline(400, "Invalid session id").await;
        };
        let name = ctx.channel.name.clone();
        let user = ctx.transport.id().to_owned();
        let kind = if self.0.media { "rtc" } else { "conversation" };
        let delivery = Arc::new(Mutex::new(()));
        let mut calls = self.0.calls.lock().await;
        if calls.contains_key(&name) {
            drop(calls);
            return ctx.decline(409, "Control channel already attached").await;
        }
        let call = if self.0.media {
            self.0.rtc.attach(&id, Control::PondSocket)
        } else {
            self.0
                .rtc
                .registry
                .attach_pcm()
                .map(|attachment| self.0.rtc.start(&id, attachment))
        };
        let Call {
            commands,
            mut events,
        } = match call {
            Ok(call) => call,
            Err(error) => {
                drop(calls);
                return ctx
                    .decline(status(error.code()).as_u16(), error.message())
                    .await;
            }
        };
        calls.insert(
            name.clone(),
            Attached {
                user: user.clone(),
                commands,
                delivery: delivery.clone(),
            },
        );
        drop(calls);
        let assigns = [
            ("session_id".into(), json!(id)),
            ("kind".into(), json!(kind)),
        ]
        .into_iter()
        .collect::<PondAssigns>();
        if let Err(error) = ctx.accept(assigns).await {
            self.0.remove(&name, &user, &delivery).await;
            return Err(error);
        }
        let routes = self.0.clone();
        let channel = ctx.channel.clone();
        tokio::spawn(async move {
            while let Some(event) = events.recv().await {
                let _delivery = delivery.lock().await;
                if !routes.is_current(&name, &delivery).await {
                    break;
                }
                if matches!(event, ControlEvent::Closed(_)) && !routes.media {
                    break;
                }
                let (event, payload) = protocol::outgoing(event, &id);
                if !matches!(
                    timeout(
                        SEND_TIMEOUT,
                        channel.broadcast_to(event, payload, std::slice::from_ref(&user))
                    )
                    .await,
                    Ok(Ok(()))
                ) {
                    break;
                }
            }
            routes.remove(&name, &user, &delivery).await;
        });
        Ok(())
    }
}

impl Routes {
    async fn is_current(&self, name: &str, delivery: &Arc<Mutex<()>>) -> bool {
        self.calls
            .lock()
            .await
            .get(name)
            .is_some_and(|attached| Arc::ptr_eq(&attached.delivery, delivery))
    }

    async fn remove(&self, name: &str, user: &str, delivery: &Arc<Mutex<()>>) {
        let _delivery = delivery.lock().await;
        let mut calls = self.calls.lock().await;
        if calls.get(name).is_some_and(|attached| {
            attached.user == user && Arc::ptr_eq(&attached.delivery, delivery)
        }) {
            calls.remove(name);
        }
    }
}

#[async_trait::async_trait]
impl LeaveHandler for Leave {
    async fn call(&self, ctx: &mut LeaveContext) -> pondsocket::Result<()> {
        let delivery = self
            .0
            .calls
            .lock()
            .await
            .get(&ctx.channel.name)
            .filter(|attached| attached.user == ctx.user.id)
            .map(|attached| attached.delivery.clone());
        if let Some(delivery) = delivery {
            self.0
                .remove(&ctx.channel.name, &ctx.user.id, &delivery)
                .await;
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl EventHandler for Receive {
    async fn call(&self, ctx: &mut EventContext) -> pondsocket::Result<()> {
        let commands = self
            .0
            .calls
            .lock()
            .await
            .get(&ctx.channel.name)
            .filter(|call| call.user == ctx.user.id)
            .map(|call| call.commands.clone());
        let result: Result<(), Status> = match commands {
            Some(commands) => match protocol::browser_command(
                &ctx.event.event,
                ctx.event.payload.clone(),
                self.0.media,
            ) {
                Ok(command) => match timeout(SEND_TIMEOUT, commands.send(command)).await {
                    Ok(Ok(())) => return Ok(()),
                    Ok(Err(_)) => Err(Status::failed_precondition("Control session is closed")),
                    Err(_) => Err(Status::resource_exhausted("Control session queue stalled")),
                },
                Err(error) => Err(error),
            },
            None => Err(Status::not_found("Control session is not attached")),
        };
        let error = result.unwrap_err();
        ctx.reply(
            "error",
            json!({
                "code":error.code().to_string(), "message":error.message(), "recoverable":true,
            }),
        )
        .await
    }
}
