//! Decoded-audio acceptance with loopback ICE and pinned media fixtures.

#[path = "support/rtc_rescue_browser.rs"]
mod rtc_rescue_browser;
#[path = "support/rtc_rescue_network.rs"]
mod rtc_rescue_network;
#[path = "support/rtc_rescue_server.rs"]
mod rtc_rescue_server;

use rtc_rescue_browser::Browser;
use rtc_rescue_server::Server;
use std::time::Duration;
use tokio::time::{sleep, timeout};

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires localhost TCP/UDP, eSpeak NG and the pinned Silero and Smart Turn fixtures"]
async fn rtc_audio_survives_socket_closure_and_creator_rescue() {
    let server = Server::start().await;
    let created = server.post("/v1/rtc/sessions", "alice").await;
    let id = created["session_id"].as_str().unwrap();
    let mut browser = Browser::new().await;
    browser
        .negotiate_socket(server.join(id, "alice").await.unwrap(), id, 1)
        .await;
    browser.verify_audio().await;
    let replacement = browser.restart_in_band(2).await;
    browser.close().await;
    let mut browser = replacement;
    browser.verify_audio().await;

    browser.set_network_paused(true);
    browser.verify_stopped().await;
    let denied = server.join(id, "bob").await;
    assert!(matches!(denied, Err(404)));
    let rescue = timeout(Duration::from_secs(15), async {
        loop {
            match server.join(id, "alice").await {
                Ok(socket) => break socket,
                Err(409) => sleep(Duration::from_millis(100)).await,
                Err(status) => panic!("the creator was refused: {status}"),
            }
        }
    })
    .await
    .expect("the server never detected the dropped UDP path");
    browser.set_network_paused(false);
    browser.negotiate_socket(rescue, id, 3).await;
    browser.verify_audio().await;
    browser.hang_up().await;
    browser.verify_stopped().await;
    browser.close().await;
}
