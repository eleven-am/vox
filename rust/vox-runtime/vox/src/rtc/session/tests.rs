//! Drives the real Session event handling with a peer and a paused ICE clock.

use tokio::time::{advance, Instant};
use webrtc::peer_connection::RTCIceConnectionState;

use super::{
    negotiation::{ConnectionEvent, ICE_DISCONNECT_GRACE},
    *,
};
use crate::grpc::wire::converse_client_message::Msg as Command;
use crate::rtc::{peer::PeerEvent, pond::ChannelSocket};

const OLD_GENERATION: u64 = 1;

async fn active() -> (Session, SocketControl) {
    let (output, _) = mpsc::channel(1);
    let route = SocketControl::new(ChannelSocket::for_test("setup"));
    route.handoff();
    route.detach("setup");
    let session = Session {
        id: "test".into(),
        output,
        route: Some(route.clone()),
        browser_events: true,
        media: true,
        owner: Owner {
            subject: "owner".into(),
        },
        playout: Arc::default(),
        connection: Connection::connected_for_test(OLD_GENERATION).await,
        browser: Browser::new(),
        previous: None,
        conversation: ConversationLink::new(),
        backlog: Backlog::default(),
    };
    (session, route)
}

async fn replacing() -> (Session, SocketControl) {
    let (mut session, route) = active().await;
    session.previous = Some(Previous {
        connection: std::mem::replace(&mut session.connection, Connection::standby()),
        browser: Browser::new(),
    });
    session.start_replacement();
    (session, route)
}

fn ice_state(state: RTCIceConnectionState) -> PeerEvent {
    PeerEvent::IceState {
        state,
        generation: Some(OLD_GENERATION),
    }
}

fn old_peer_ice(state: RTCIceConnectionState) -> ConnectionEvent {
    ConnectionEvent::Peer(ice_state(state))
}

async fn disconnect_current(session: &mut Session) {
    session
        .connection
        .peer_event(
            ice_state(RTCIceConnectionState::Disconnected),
            &mut session.browser,
            &session.playout,
        )
        .await;
}

#[tokio::test(start_paused = true)]
async fn old_peer_failure_abandons_replacement_without_waiting_for_grace() {
    let (mut session, route) = replacing().await;
    session
        .previous_connection_event(old_peer_ice(RTCIceConnectionState::Failed))
        .await
        .unwrap();
    assert!(session.previous.is_none());
    assert_eq!(session.connection.generation(), Some(OLD_GENERATION));
    assert!(route.reserve(ChannelSocket::for_test("rescue"), Instant::now()));
}

#[tokio::test(start_paused = true)]
async fn a_sustained_old_peer_disconnect_allows_rescue_after_grace() {
    let (mut session, route) = replacing().await;
    let start = Instant::now();
    session
        .previous_connection_event(old_peer_ice(RTCIceConnectionState::Disconnected))
        .await
        .unwrap();
    assert!(!route.reserve(ChannelSocket::for_test("early"), Instant::now()));

    let event = session
        .previous
        .as_mut()
        .unwrap()
        .connection
        .next_event(false)
        .await;
    assert_eq!(start.elapsed(), ICE_DISCONNECT_GRACE);
    session.previous_connection_event(event).await.unwrap();
    assert!(session.previous.is_none());
    assert!(route.reserve(ChannelSocket::for_test("rescue"), Instant::now()));
}

#[tokio::test(start_paused = true)]
async fn old_peer_recovery_before_grace_keeps_replacement_in_flight() {
    use futures_util::FutureExt;

    let (mut session, route) = replacing().await;
    session
        .previous_connection_event(old_peer_ice(RTCIceConnectionState::Disconnected))
        .await
        .unwrap();
    advance(ICE_DISCONNECT_GRACE / 2).await;
    session
        .previous_connection_event(old_peer_ice(RTCIceConnectionState::Connected))
        .await
        .unwrap();
    advance(ICE_DISCONNECT_GRACE).await;

    assert!(!route.reserve(ChannelSocket::for_test("rescue"), Instant::now()));
    let old = &mut session.previous.as_mut().unwrap().connection;
    assert!(old.is_connected());
    assert!(old.next_event(false).now_or_never().is_none());
}

#[tokio::test(start_paused = true)]
async fn an_in_band_restart_is_admitted_during_the_ice_disconnect_grace() {
    let (mut session, route) = active().await;
    disconnect_current(&mut session).await;

    assert_eq!(route.phase(), SocketPhase::DataChannel);
    assert!(!session.connection.is_connected());
    session.check_replacement(Some(OLD_GENERATION + 1)).unwrap();
}

#[tokio::test(start_paused = true)]
async fn a_sustained_current_ice_disconnect_opens_rescue_after_grace() {
    let (mut session, route) = active().await;
    disconnect_current(&mut session).await;
    let start = Instant::now();
    assert!(!route.reserve(ChannelSocket::for_test("early"), start));

    let event = session.connection.next_event(false).await;
    assert!(matches!(event, ConnectionEvent::IceDisconnectTimedOut));
    assert_eq!(start.elapsed(), ICE_DISCONNECT_GRACE);
    session.connection_event(event).await.unwrap();

    assert!(route.reserve(ChannelSocket::for_test("rescue"), Instant::now()));
    assert!(session.check_replacement(Some(OLD_GENERATION + 1)).is_err());
}

mod control;
