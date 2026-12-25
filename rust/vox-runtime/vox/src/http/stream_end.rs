//! How an audio WebSocket ends: normally, after reporting a failure, or
//! because the caller's credential expired.

use axum::extract::ws::{close_code, CloseFrame, Message, WebSocket};
use serde::Serialize;
use tokio::time::timeout;

use super::realtime::{send_json, send_message, IO_TIMEOUT};
use crate::access::{Deadline, Expired};

const CREDENTIAL_EXPIRED: u16 = 4401;

/// Runs `stream` over `ws` for no longer than `deadline`, then ends `ws`. A
/// stream that failed is reported to the client as the event `report`
/// builds from the error, then closed normally; one that outlived the
/// deadline is closed with code 4401 and the reason `credential expired`,
/// and the client reconnects with a fresh credential.
pub(super) async fn run_until<E, V: Serialize>(
    ws: &mut WebSocket,
    deadline: Deadline,
    stream: impl AsyncFnOnce(&mut WebSocket) -> Result<(), E>,
    report: impl FnOnce(&E) -> V,
) {
    match deadline.limit(stream(&mut *ws)).await {
        Ok(Ok(())) => close(ws, close_code::NORMAL, "").await,
        Ok(Err(error)) => {
            let _ = send_json(ws, report(&error)).await;
            close(ws, close_code::NORMAL, "").await;
        }
        Err(Expired) => close(ws, CREDENTIAL_EXPIRED, "credential expired").await,
    }
}

async fn close(ws: &mut WebSocket, code: u16, reason: &'static str) {
    let frame = Message::Close(Some(CloseFrame {
        code,
        reason: reason.into(),
    }));
    if send_message(ws, frame).await.is_ok() {
        let _ = timeout(IO_TIMEOUT, async {
            while let Some(Ok(message)) = ws.recv().await {
                if matches!(message, Message::Close(_)) {
                    break;
                }
            }
        })
        .await;
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use axum::{extract::WebSocketUpgrade, response::Response, routing::get, Router};
    use tokio::net::TcpListener;
    use tokio_stream::StreamExt;
    use tokio_tungstenite::{connect_async, tungstenite::Message as Wire};

    use super::*;

    async fn serve(handler: Router) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, handler).await.unwrap() });
        format!("ws://{address}/stream")
    }

    async fn closing(url: &str) -> (u16, String) {
        let (mut client, _) = connect_async(url).await.unwrap();
        loop {
            match client.next().await.unwrap().unwrap() {
                Wire::Close(Some(frame)) => {
                    return (frame.code.into(), frame.reason.to_string());
                }
                Wire::Text(_) | Wire::Binary(_) | Wire::Ping(_) | Wire::Pong(_) => {}
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    fn stream_that(run: impl Fn() -> Result<(), String> + Clone + Send + Sync + 'static) -> Router {
        Router::new().route(
            "/stream",
            get(move |upgrade: WebSocketUpgrade| {
                let run = run.clone();
                async move {
                    Response::from(upgrade.on_upgrade(move |mut ws| async move {
                        let stream = async |_: &mut WebSocket| run();
                        run_until(&mut ws, Deadline::unbounded(), stream, |error: &String| {
                            error.clone()
                        })
                        .await;
                    }))
                }
            }),
        )
    }

    #[tokio::test]
    async fn a_finished_stream_closes_normally() {
        let url = serve(stream_that(|| Ok(()))).await;
        assert_eq!(closing(&url).await, (1000, String::new()));
    }

    #[tokio::test]
    async fn a_failed_stream_reports_the_error_before_closing() {
        let url = serve(stream_that(|| Err("Missing stream config".into()))).await;
        let (mut client, _) = connect_async(&url).await.unwrap();
        assert_eq!(
            client.next().await.unwrap().unwrap(),
            Wire::Text("\"Missing stream config\"".into())
        );
        assert!(matches!(
            client.next().await.unwrap().unwrap(),
            Wire::Close(Some(frame)) if u16::from(frame.code) == 1000
        ));
    }

    #[tokio::test]
    async fn a_stream_that_outlives_its_deadline_closes_with_4401() {
        let handler = Router::new().route(
            "/stream",
            get(|upgrade: WebSocketUpgrade| async move {
                Response::from(upgrade.on_upgrade(|mut ws| async move {
                    let deadline = Deadline::of(
                        Some(std::time::SystemTime::now() + Duration::from_millis(150)),
                        std::time::SystemTime::now(),
                        Duration::from_secs(3600),
                    );
                    let stream = async |_: &mut WebSocket| std::future::pending().await;
                    run_until(&mut ws, deadline, stream, |error: &String| error.clone()).await;
                }))
            }),
        );
        let url = serve(handler).await;
        assert_eq!(closing(&url).await, (4401, "credential expired".to_owned()));
    }
}
