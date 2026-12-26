//! Closing an audio WebSocket after its stream finishes.

use axum::extract::ws::{close_code, CloseFrame, Message, WebSocket};
use serde::Serialize;
use tokio::time::timeout;

use super::realtime::{send_json, send_message, IO_TIMEOUT};

/// Runs `stream` and reports a failure event before closing the socket.
pub(super) async fn run_and_close<E, V: Serialize>(
    ws: &mut WebSocket,
    stream: impl AsyncFnOnce(&mut WebSocket) -> Result<(), E>,
    report: impl FnOnce(&E) -> V,
) {
    if let Err(error) = stream(ws).await {
        let _ = send_json(ws, report(&error)).await;
    }
    close(ws).await;
}

async fn close(ws: &mut WebSocket) {
    let frame = Message::Close(Some(CloseFrame {
        code: close_code::NORMAL,
        reason: "".into(),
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
    use axum::{extract::WebSocketUpgrade, response::Response, routing::get, Router};
    use tokio::net::TcpListener;
    use tokio_stream::StreamExt;
    use tokio_tungstenite::{connect_async, tungstenite::Message as Wire};

    use super::*;

    async fn serve(handler: Router, path: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, handler).await.unwrap() });
        format!("ws://{address}{path}")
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
                        run_and_close(&mut ws, stream, |error: &String| error.clone()).await;
                    }))
                }
            }),
        )
    }

    #[tokio::test]
    async fn a_finished_stream_closes_normally() {
        let url = serve(stream_that(|| Ok(())), "/stream").await;
        assert_eq!(closing(&url).await, (1000, String::new()));
    }

    #[tokio::test]
    async fn a_failed_stream_reports_the_error_before_closing() {
        let url = serve(
            stream_that(|| Err("Missing stream config".into())),
            "/stream",
        )
        .await;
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
    async fn an_admitted_websocket_outlives_the_callers_credential() {
        use std::time::{Duration, SystemTime};

        use tokio_tungstenite::tungstenite::{client::IntoClientRequest, Error};

        use crate::access::testing::FakeIsis;

        let isis = FakeIsis::new().await;
        let path = "/v1/audio/speech/stream";
        let router = Router::new().route(
            path,
            get(|upgrade: WebSocketUpgrade| async move {
                upgrade.on_upgrade(|mut ws| async move {
                    run_and_close(
                        &mut ws,
                        async |ws| {
                            tokio::time::sleep(Duration::from_millis(2200)).await;
                            send_message(ws, Message::Text("after expiry".into())).await
                        },
                        |_| "stream failed",
                    )
                    .await;
                })
            }),
        );
        let url = serve(super::super::guard(router, isis.access.clone()), path).await;
        assert!(matches!(
            connect_async(&url).await,
            Err(Error::Http(response)) if response.status() == 401
        ));
        let caller = FakeIsis::caller("alice", &["vox:speak"], Some(Duration::from_secs(2)));
        let expiry = caller.credential_expires.unwrap();
        let mut request = url.into_client_request().unwrap();
        request
            .headers_mut()
            .insert("x-isis-assertion", isis.assertion(&caller).parse().unwrap());
        let (mut client, _) = connect_async(request).await.unwrap();
        let next = timeout(Duration::from_secs(5), client.next())
            .await
            .unwrap();
        assert_eq!(next.unwrap().unwrap(), Wire::Text("after expiry".into()));
        assert!(SystemTime::now() >= expiry);
    }
}
