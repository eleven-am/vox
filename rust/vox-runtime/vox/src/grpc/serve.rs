//! Entry points that serve every Vox gRPC service on one tonic server.

use std::{net::SocketAddr, sync::Arc};

use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::{server::Router, Server};
use tower::layer::util::{Identity, Stack};
use vox_stt::SmartTurn;

use super::{audio, closing, conversation, models, realtime, reflection};
use crate::{http::DEFAULT_UPLOAD_BYTES, rtc::Rtc, shutdown::ShutdownSignal, Vox};

/// The tonic router holding every service behind the stream-closing layer.
type Services = Router<Stack<closing::CloseStreams, Identity>>;

/// Serves every service except RTC on `listen` with the default upload
/// limit, until the server fails.
pub async fn serve(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    listen: SocketAddr,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    services(
        vox,
        smart_turn,
        key,
        None,
        DEFAULT_UPLOAD_BYTES,
        ShutdownSignal::never(),
    )
    .serve(listen)
    .await
}

/// Serves every service except RTC on `listener` with the default upload
/// limit, until the server fails.
pub async fn serve_listener(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    listener: TcpListener,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    services(
        vox,
        smart_turn,
        key,
        None,
        DEFAULT_UPLOAD_BYTES,
        ShutdownSignal::never(),
    )
    .serve_with_incoming(TcpListenerStream::new(listener))
    .await
}

/// Serves every service, including RTC, on `listener` with the default
/// upload limit, until the server fails.
pub async fn serve_with_rtc(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    rtc: Arc<Rtc>,
    listener: TcpListener,
    key: Option<String>,
) -> Result<(), tonic::transport::Error> {
    serve_with_rtc_upload_limit(
        vox,
        smart_turn,
        rtc,
        listener,
        key,
        DEFAULT_UPLOAD_BYTES,
        ShutdownSignal::never(),
    )
    .await
}

/// Serves every gRPC service, including RTC, on `listener` with the given
/// upload limit. Once `shutdown` fires the server stops accepting
/// connections, response streams still open after the stream grace period
/// end with `UNAVAILABLE`, and the call returns when the connections close.
pub async fn serve_with_rtc_upload_limit(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    rtc: Arc<Rtc>,
    listener: TcpListener,
    key: Option<String>,
    upload_bytes: usize,
    shutdown: ShutdownSignal,
) -> Result<(), tonic::transport::Error> {
    services(
        vox,
        smart_turn,
        key,
        Some(rtc),
        upload_bytes,
        shutdown.clone(),
    )
    .serve_with_incoming_shutdown(TcpListenerStream::new(listener), shutdown.requested())
    .await
}

fn services(
    vox: Arc<Vox>,
    smart_turn: SmartTurn,
    key: Option<String>,
    rtc: Option<Arc<Rtc>>,
    upload_bytes: usize,
    shutdown: ShutdownSignal,
) -> Services {
    let rtc = rtc.map(|rtc| rtc.grpc(key.clone()));
    Server::builder()
        .layer(closing::close_streams(shutdown))
        .add_service(reflection::service(rtc.is_some()))
        .add_service(conversation::service(vox.clone(), smart_turn, key.clone()))
        .add_service(audio::health_service(vox.clone(), key.clone()))
        .add_service(models::service(vox.clone(), key.clone()))
        .add_service(audio::synthesis_service(
            vox.clone(),
            key.clone(),
            upload_bytes,
        ))
        .add_service(realtime::service(vox.clone(), key.clone()))
        .add_service(audio::transcription_service(vox, key, upload_bytes))
        .add_optional_service(rtc)
}
