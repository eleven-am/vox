//! Exercises terminal delivery through the active call and recipient worker.

use std::{
    future::pending,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use pondsocket::{
    channel::{ChannelConfig, OutgoingRegistration},
    Channel, Event, Options, Transport, TransportType,
};
use pondsocket_common::PondAssigns;
use serde_json::Value;
use tracing::level_filters::LevelFilter;

use super::*;
use crate::{
    logging::{capture::Captured, Format, Settings},
    rtc::pond::channels::FinishRtcSocket,
};

#[derive(Default)]
struct StalledWriter {
    send_attempted: AtomicBool,
    closed: AtomicBool,
}

#[async_trait::async_trait]
impl Transport for StalledWriter {
    fn id(&self) -> &str {
        "browser"
    }

    async fn send_event(&self, _: Event) -> pondsocket::Result<()> {
        self.send_attempted.store(true, Ordering::Relaxed);
        pending().await
    }

    async fn close(&self) -> pondsocket::Result<()> {
        self.closed.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn transport_type(&self) -> TransportType {
        TransportType::InMemory
    }

    async fn is_active(&self) -> bool {
        !self.closed.load(Ordering::Relaxed)
    }

    async fn get_assign(&self, _: &str) -> Option<Value> {
        None
    }

    async fn set_assign(&self, _: &str, _: Value) {}

    async fn clone_assigns(&self) -> PondAssigns {
        PondAssigns::new()
    }
}

#[tokio::test(start_paused = true)]
async fn terminal_delivery_timeout_logs_a_warning_and_closes_the_socket() {
    let channel = Channel::new(ChannelConfig {
        name: "/rtc/test".into(),
        endpoint_path: "/".into(),
        options: Options {
            internal_queue_timeout: Duration::from_secs(1),
            ..Options::default()
        },
        pubsub: None,
        event_handlers: Vec::new(),
        outgoing_handlers: TERMINAL_RTC_EVENTS
            .into_iter()
            .map(|name| OutgoingRegistration {
                pattern: name.into(),
                handler: Arc::new(FinishRtcSocket),
            })
            .collect(),
        leave_handler: None,
        lobby: Default::default(),
    });
    channel.start().await.unwrap();
    let writer = Arc::new(StalledWriter::default());
    channel.add_user(writer.clone()).await.unwrap();
    let socket = ChannelSocket::with_transport(channel.clone(), writer.clone());
    let call = ActiveCall {
        owner: "owner".into(),
        commands: mpsc::channel(1).0,
        control: SocketControl::new(socket),
    };
    let (events, input) = mpsc::channel(1);
    events
        .try_send(ControlEvent::Closed("finished".into()))
        .unwrap();
    drop(events);
    let captured = Captured::start(Settings {
        level: LevelFilter::WARN,
        format: Format::Plain,
    });

    call.deliver("test", input).await;

    assert!(writer.send_attempted.load(Ordering::Relaxed));
    assert!(!writer.is_active().await);
    assert!(call.control.socket().is_none());
    let lines = captured.lines();
    assert!(
        lines.iter().any(|line| {
            line.contains("WARNING")
                && line.contains("RTC terminal event delivery unconfirmed before socket close")
                && line.contains("session_id=test")
                && line.contains("event=rtc.session.closed")
                && line.contains("direct delivery timed out")
        }),
        "{lines:?}"
    );
    channel.close().await.unwrap();
}
