//! Decoded-audio acceptance with loopback ICE and pinned media fixtures.
//! The Rust release workflow runs these explicitly with its bundled fixtures.

#[path = "support/isis.rs"]
#[allow(
    dead_code,
    reason = "these tests use service assertions against their own fake gateway"
)]
mod isis;
#[path = "support/rtc_rescue_audio.rs"]
mod rtc_rescue_audio;
#[path = "support/rtc_rescue_browser.rs"]
mod rtc_rescue_browser;
#[path = "support/rtc_rescue_network.rs"]
mod rtc_rescue_network;
#[path = "support/rtc_rescue_server.rs"]
mod rtc_rescue_server;
#[path = "support/rtc_rescue_signals.rs"]
mod rtc_rescue_signals;
#[path = "support/rtc_rescue_wire.rs"]
mod rtc_rescue_wire;

use rtc_rescue_browser::Browser;
use rtc_rescue_server::{Server, Socket};
use serde_json::Value;
use std::time::Duration;
use tokio::time::timeout;
use tokio_stream::StreamExt;
use tokio_tungstenite::tungstenite::Message;

const CREATOR: &str = "alice";
const CALL_LIMIT: usize = 16;
const CLOSE_DEADLINE: Duration = Duration::from_secs(20);
const SETUP_CLOSE_DEADLINE: Duration = Duration::from_secs(36);
const IMMEDIATE_RESCUE_DEADLINE: Duration = Duration::from_secs(3);

async fn live_call(server: &Server) -> (String, Browser) {
    let id = server.create(CREATOR).await;
    let mut browser = Browser::new().await;
    browser
        .negotiate_socket(server.join(&id, CREATOR).await.unwrap(), &id, 1)
        .await;
    (id, browser)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the Rust release workflow supplies pinned model fixtures, eSpeak NG and localhost sockets"]
async fn audio_survives_setup_socket_closure() {
    let server = Server::start().await;
    let (_, browser) = live_call(&server).await;
    browser.verify_audio("after closing the setup socket").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the Rust release workflow supplies pinned model fixtures, eSpeak NG and localhost sockets"]
async fn data_channel_hangup_stops_decoded_audio() {
    let server = Server::start().await;
    let (_, browser) = live_call(&server).await;
    browser.verify_audio("before hang-up").await;
    browser.hang_up().await;
    browser.verify_stopped("after data-channel hang-up").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the Rust release workflow supplies pinned model fixtures, eSpeak NG and localhost sockets"]
async fn in_band_restart_keeps_audio_until_replacement_is_ready() {
    let server = Server::start().await;
    let (_, browser) = live_call(&server).await;
    let mut replacement = browser.stage_replacement(2).await;
    browser
        .verify_audio("while replacement UDP traffic is blocked")
        .await;
    browser.finish_replacement(&mut replacement, 2).await;
    replacement
        .verify_audio("after the replacement handoff")
        .await;
    browser.verify_stopped("on the superseded peer").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the Rust release workflow supplies pinned model fixtures, eSpeak NG and localhost sockets"]
async fn creator_rescue_restores_decoded_audio_after_a_udp_outage() {
    let server = Server::start().await;
    let (id, mut browser) = live_call(&server).await;
    browser.set_network_paused(true);
    browser.verify_stopped("during a UDP outage").await;
    let rescue = server.rescue(&id, CREATOR).await;
    browser.set_network_paused(false);
    browser.negotiate_socket(rescue, &id, 2).await;
    browser
        .verify_audio("after socket rescue restarted ICE on the same peer")
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the Rust release workflow supplies pinned model fixtures, eSpeak NG and localhost sockets"]
async fn a_different_subject_cannot_rescue_the_call() {
    let server = Server::start().await;
    let (id, browser) = live_call(&server).await;
    browser.close_control().await;
    let rescue = server.rescue(&id, CREATOR).await;
    drop(rescue);
    assert!(matches!(server.join(&id, "bob").await, Err(404)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the Rust release workflow supplies pinned model fixtures, eSpeak NG and localhost sockets"]
async fn losing_the_old_control_path_during_replacement_still_allows_rescue() {
    let server = Server::start().await;
    let (id, mut browser) = live_call(&server).await;
    let replacement = browser.stage_replacement(2).await;
    browser.close_control().await;
    let rescue = server
        .rescue_within(&id, CREATOR, IMMEDIATE_RESCUE_DEADLINE)
        .await;
    browser.reopen_control().await;
    browser.negotiate_socket(rescue, &id, 3).await;
    browser
        .verify_audio("after rolling back a replacement with a failed old control path")
        .await;
    replacement.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the Rust release workflow supplies pinned model fixtures, eSpeak NG and localhost sockets"]
async fn rescue_timeout_closes_the_session_and_releases_the_call_slot() {
    let server = Server::start().await;
    let (id, browser) = live_call(&server).await;
    let mut held = Vec::new();
    for _ in 1..CALL_LIMIT {
        let pending = server.create(CREATOR).await;
        held.push(server.join(&pending, CREATOR).await.unwrap());
    }
    let waiting = server.create(CREATOR).await;
    assert!(matches!(server.join(&waiting, CREATOR).await, Err(429)));

    browser.close_control().await;
    let mut rescue = server.rescue(&id, CREATOR).await;
    let terminal = read_terminal(&mut rescue, CLOSE_DEADLINE).await;
    assert_eq!(terminal.len(), 1);
    assert_eq!(terminal[0]["event"], "rtc.session.closed");
    assert_eq!(terminal[0]["payload"]["reason"], "rescue_timeout");
    assert!(server.join(&waiting, CREATOR).await.is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the Rust release workflow supplies pinned model fixtures, eSpeak NG and localhost sockets"]
async fn setup_timeout_delivers_the_error_and_closed_before_the_close_frame() {
    let server = Server::start().await;
    let id = server.create(CREATOR).await;
    let browser = Browser::new().await;
    browser.set_network_paused(true);
    let mut socket = server.join(&id, CREATOR).await.unwrap();
    browser.send_socket_offer(&mut socket, &id, 1).await;
    let terminal = read_terminal(&mut socket, SETUP_CLOSE_DEADLINE).await;
    let names = terminal
        .iter()
        .map(|message| message["event"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(names, ["rtc.signaling_error", "rtc.session.closed"]);
    assert_eq!(
        terminal[0]["payload"]["message"],
        "RTC connection timed out"
    );
    assert_eq!(terminal[1]["payload"]["reason"], "session_failed");
}

async fn read_terminal(socket: &mut Socket, budget: Duration) -> Vec<Value> {
    timeout(budget, async {
        let mut terminal = Vec::new();
        while let Some(frame) = socket.next().await {
            match frame.unwrap() {
                Message::Text(text) => {
                    let event: Value = serde_json::from_str(&text).unwrap();
                    if matches!(
                        event["event"].as_str(),
                        Some("rtc.signaling_error" | "rtc.session.closed")
                    ) {
                        terminal.push(event);
                    }
                }
                Message::Close(_) => return terminal,
                _ => (),
            }
        }
        panic!("the expired RTC socket did not send a close frame");
    })
    .await
    .expect("the RTC socket outlived its deadline")
}
