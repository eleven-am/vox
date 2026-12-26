//! Exercises the session loop with a conversation whose receiver can stop reading.

mod harness;
use harness::*;

use super::*;
use tokio::time::Duration;

const PROMPT: Duration = Duration::from_millis(100);
const WATCHDOG: Duration = backlog::COMMAND_TIMEOUT.saturating_add(PROMPT);

#[tokio::test(start_paused = true)]
async fn consecutive_browser_commands_reach_the_conversation_in_order() {
    let (mut call, mut browser, mut input) = data_call().await;
    let capacity = input.max_capacity();
    for _ in 0..capacity {
        browser.command("response.cancel", json!({})).await;
    }
    let mut expected = Vec::new();
    for (event, payload) in [
        ("response.cancel", json!({})),
        ("response.start", json!({})),
        ("response.delta", json!({"delta":"hello"})),
        ("response.commit", json!({})),
    ] {
        let ControlCommand::Conversation(command) =
            protocol::browser_command(event, payload.clone(), true).unwrap()
        else {
            panic!("expected a conversation command for {event}")
        };
        expected.push(command);
        browser.command(event, payload).await;
    }
    browser.command("rtc.offer", json!({})).await;
    let report = timeout(PROMPT, browser.event())
        .await
        .expect("offer must bypass the full queue");
    assert_eq!(report["event"], "rtc.signaling_error");
    assert_eq!(report["payload"]["code"], "command_invalid");
    for _ in 0..capacity {
        assert!(matches!(
            input.try_recv().unwrap(),
            Some(Command::ResponseCancel(_))
        ));
    }
    for command in expected {
        assert_eq!(
            timeout(PROMPT, input.recv()).await.unwrap().unwrap(),
            Some(command)
        );
    }
    browser.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn data_hangup_bypasses_a_stalled_conversation() {
    let (mut call, browser, input) = data_call().await;
    browser.fill(&input).await;
    browser.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn socket_hangup_bypasses_a_stalled_conversation() {
    let (mut call, input) = socket_call().await;
    call.fill(&input).await;
    call.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn stalled_browser_command_reports_its_deadline_on_data() {
    let (mut call, mut browser, input) = data_call().await;
    browser.fill(&input).await;
    let start = Instant::now();
    let report = timeout(WATCHDOG, browser.event()).await.unwrap();
    assert!(start.elapsed() >= backlog::COMMAND_TIMEOUT);
    assert_eq!(report["event"], "error");
    assert_eq!(
        report["payload"]["message"],
        "RTC conversation queue stalled"
    );
    browser.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn stalled_socket_command_reports_its_deadline_on_socket() {
    let (mut call, input) = socket_call().await;
    call.fill(&input).await;
    let start = Instant::now();
    let report = timeout(WATCHDOG, call.output.recv()).await.unwrap();
    assert!(start.elapsed() >= backlog::COMMAND_TIMEOUT);
    assert!(
        matches!(report, Some(ControlEvent::Conversation(Event::Error(error))) if error.recoverable && error.message == "RTC conversation queue stalled")
    );
    call.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn failed_replacement_ready_keeps_the_original_control_path_live() {
    let (mut session, route) = replacing().await;
    let mut original = connect(&mut session.previous.as_mut().unwrap().browser).await;
    session.connection = Connection::connected_for_test(OLD_GENERATION + 1).await;
    let mut replacement = attach(&mut session.browser).await;
    let (mut call, input) = start_conversation(session, &mut original).await;
    original.fill(&input).await;
    original.command("rtc.offer", json!({})).await;
    let barrier = timeout(PROMPT, original.event()).await.unwrap();
    assert_eq!(barrier["payload"]["code"], "command_invalid");
    replacement.fail_open().await;
    let report = timeout(PROMPT, original.event()).await.unwrap();
    assert_eq!(report["event"], "rtc.signaling_error");
    assert_eq!(report["payload"]["generation"], OLD_GENERATION + 1);
    assert_eq!(route.phase(), SocketPhase::DataChannel);
    original.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn failed_initial_ready_allows_socket_rescue() {
    let (mut session, _) = active().await;
    let route = SocketControl::new(ChannelSocket::for_test("setup"));
    session.route = Some(route.clone());
    let mut channel = attach(&mut session.browser).await;
    let mut call = Running::start(session);
    assert!(matches!(
        call.output.recv().await,
        Some(ControlEvent::Attached)
    ));
    channel.fail_open().await;
    channel.detached().await;
    assert!(route.socket().is_none());
    assert!(route.reserve(ChannelSocket::for_test("rescue"), Instant::now()));
    call.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn saturated_backlog_reports_overflow_and_still_accepts_hangup() {
    let (mut call, mut browser, input) = data_call().await;
    browser.fill(&input).await;
    for _ in 0..backlog::BACKLOG_CAPACITY {
        browser.command("response.start", json!({})).await;
    }
    let report = timeout(PROMPT, browser.event()).await.unwrap();
    assert_eq!(report["payload"]["message"], "RTC conversation queue full");
    browser.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn retained_peer_can_hang_up_while_conversation_is_stalled() {
    let (mut session, _) = replacing().await;
    let mut original = connect(&mut session.previous.as_mut().unwrap().browser).await;
    let (mut call, input) = start_conversation(session, &mut original).await;
    original.fill(&input).await;
    original.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn socket_queue_expiry_follows_the_handoff() {
    let (mut session, _) = active().await;
    session.route = Some(SocketControl::new(ChannelSocket::for_test("setup")));
    let mut browser = attach(&mut session.browser).await;
    let (mut call, input) = start_socket(session).await;
    call.fill(&input).await;
    call.barrier().await;
    browser.open().await;
    assert_eq!(browser.event().await["event"], "rtc.control.ready");
    let report = timeout(WATCHDOG, browser.event()).await.unwrap();
    assert_eq!(report["event"], "error");
    assert_eq!(
        report["payload"]["message"],
        "RTC conversation queue stalled"
    );
    browser.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn failed_replacement_ice_immediately_releases_the_restart_slot() {
    let (mut session, route) = replacing().await;
    let mut original = connect(&mut session.previous.as_mut().unwrap().browser).await;
    session.connection = Connection::connected_for_test(OLD_GENERATION + 1).await;
    let event = PeerEvent::IceState {
        state: RTCIceConnectionState::Failed,
        generation: Some(OLD_GENERATION + 1),
    };
    session
        .connection_event(ConnectionEvent::Peer(event))
        .await
        .unwrap();
    assert_eq!(route.phase(), SocketPhase::DataChannel);
    session.check_replacement(Some(OLD_GENERATION + 2)).unwrap();
    assert_eq!(original.event().await["event"], "rtc.signaling_error");
}

#[tokio::test(start_paused = true)]
async fn failed_replacement_channel_restores_control_immediately() {
    let (mut session, route) = replacing().await;
    let mut original = connect(&mut session.previous.as_mut().unwrap().browser).await;
    let replacement = attach(&mut session.browser).await;
    let (mut call, _input) = start_conversation(session, &mut original).await;
    replacement.close().await;
    let report = timeout(PROMPT, original.event()).await.unwrap();
    assert_eq!(report["event"], "rtc.signaling_error");
    assert_eq!(route.phase(), SocketPhase::DataChannel);
    original.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn application_events_follow_the_retained_control_channel() {
    let (mut session, _) = replacing().await;
    let mut original = connect(&mut session.previous.as_mut().unwrap().browser).await;
    let (mut call, _input) = start_conversation(session, &mut original).await;
    original
        .command("client.event", json!({"event":"status","payload":42}))
        .await;
    let report = timeout(PROMPT, original.event()).await.unwrap();
    assert_eq!(report["event"], "status");
    original.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn answered_setup_can_rejoin_after_socket_loss() {
    let route = SocketControl::new(ChannelSocket::for_test("setup"));
    route.offered();
    route.detach("setup");
    assert_eq!(route.handoff(), Handoff::None);
    assert!(route.reserve(ChannelSocket::for_test("rescue"), Instant::now()));
    assert!(route.confirm("rescue"));
}

#[tokio::test(start_paused = true)]
async fn expired_data_command_reports_on_rejoined_socket() {
    let (mut session, route) = active().await;
    let mut original = connect(&mut session.browser).await;
    let (mut call, input) = start_conversation(session, &mut original).await;
    original.fill(&input).await;
    original.close().await;
    original.detached().await;
    assert!(route.reserve(ChannelSocket::for_test("rescue"), Instant::now()));
    assert!(route.confirm("rescue"));
    let report = timeout(WATCHDOG, call.output.recv()).await.unwrap();
    assert!(
        matches!(report, Some(ControlEvent::Conversation(Event::Error(error))) if error.message == "RTC conversation queue stalled")
    );
    call.hang_up().await;
    call.expect_hangup().await;
}

#[tokio::test(start_paused = true)]
async fn losing_setup_during_idle_select_replaces_the_original_connection_deadline() {
    let (mut session, _) = active().await;
    session.connection = Connection::connecting_for_test(OLD_GENERATION).await;
    let route = SocketControl::new(ChannelSocket::for_test("setup"));
    route.offered();
    session.route = Some(route.clone());
    let mut call = Running::start(session);
    assert!(matches!(
        call.output.recv().await,
        Some(ControlEvent::Attached)
    ));
    advance(CONNECT_TIMEOUT - PROMPT).await;
    route.detach("setup");
    advance(PROMPT + PROMPT).await;
    tokio::task::yield_now().await;
    assert!(route.reserve(ChannelSocket::for_test("retry"), Instant::now()));
    call.hang_up().await;
    call.expect_hangup().await;
}
