use super::*;

fn lost_path() -> SocketControl {
    let route = SocketControl::new(ChannelSocket::for_test("setup"));
    assert_eq!(route.handoff(), Handoff::Socket);
    route.detach("setup");
    assert!(route.start_or_continue_recovery());
    route
}

#[tokio::test(start_paused = true)]
async fn a_session_route_expires_and_rejects_late_rescue() {
    let route = lost_path();
    let started = Instant::now();
    assert_eq!(route.wait_for_end().await, RouteEnd::RescueTimeout);
    assert_eq!(started.elapsed(), RESCUE_GRACE);
    assert_eq!(route.phase(), SocketPhase::Ended);
    assert!(!route.reserve(ChannelSocket::for_test("late"), Instant::now()));
}

#[tokio::test(start_paused = true)]
async fn accepting_near_expiry_arms_a_separate_restart_deadline() {
    let route = lost_path();
    tokio::time::advance(Duration::from_secs(14)).await;
    let joined = Instant::now();
    assert!(route.reserve(ChannelSocket::for_test("rescue"), joined));
    assert!(route.confirm("rescue"));
    let task = tokio::spawn({
        let route = route.clone();
        async move { route.wait_for_end().await }
    });
    tokio::time::advance(Duration::from_secs(1)).await;
    assert!(!task.is_finished());
    assert_eq!(task.await.unwrap(), RouteEnd::RescueTimeout);
    assert_eq!(joined.elapsed(), RESCUE_RESTART_TIMEOUT);
}

#[tokio::test(start_paused = true)]
async fn recovery_waits_for_a_reserved_socket_and_then_releases_it() {
    let route = lost_path();
    assert!(route.reserve(ChannelSocket::for_test("rescue"), Instant::now()));
    assert_eq!(route.handoff(), Handoff::None);
    assert!(route.socket().is_none());
    assert!(route.confirm("rescue"));
    assert_eq!(route.handoff(), Handoff::None);
    route.offered();
    assert_eq!(route.handoff(), Handoff::Socket);
    route.detach("rescue");
    assert!(route.start_or_continue_recovery());
    assert!(route.reserve(ChannelSocket::for_test("second"), Instant::now()));
}

#[tokio::test(start_paused = true)]
async fn recovery_or_teardown_before_reservation_refuses_a_late_socket() {
    let route = lost_path();
    assert_eq!(route.handoff(), Handoff::DataChannel);
    assert!(!route.reserve(ChannelSocket::for_test("recovered"), Instant::now()));
    assert!(route.start_or_continue_recovery());
    assert!(route.reserve(ChannelSocket::for_test("ending"), Instant::now()));
    route.end();
    assert!(!route.confirm("ending"));
    route.detach("ending");
    assert!(!route.reserve(ChannelSocket::for_test("ended"), Instant::now()));
    assert_eq!(route.phase(), SocketPhase::Ended);
}

#[tokio::test(start_paused = true)]
async fn dropped_restart_waits_for_a_fresh_socket_even_if_the_channel_opens() {
    let route = lost_path();
    assert!(route.reserve(ChannelSocket::for_test("first"), Instant::now()));
    assert!(route.confirm("first"));
    route.offered();
    route.detach("first");
    assert_eq!(route.handoff(), Handoff::None);
    assert!(route.reserve(ChannelSocket::for_test("retry"), Instant::now()));
}
