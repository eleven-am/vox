//! In-memory data channel and stalled speech engine for drive-loop tests.

use super::*;
use crate::{
    conversation::OutputPlayout,
    grpc::wire,
    rtc::{engine::Engine, peer::Network, registry::Registry, session::transport::Transport, Ice},
};
use serde_json::Value;
use tokio::{sync::Mutex, task::JoinHandle};
use webrtc::data_channel::{DataChannelEvent, RTCDataChannelMessage};

type Input = mpsc::Receiver<Option<Command>>;

struct Stalled(mpsc::Sender<Input>);

#[async_trait::async_trait]
impl Engine for Stalled {
    async fn run(
        self: Arc<Self>,
        _: wire::ConversationSessionUpdate,
        commands: Input,
        _output: mpsc::Sender<Event>,
        _: Option<Arc<dyn OutputPlayout>>,
    ) -> Result<(), Error> {
        self.0.send(commands).await.unwrap();
        std::future::pending().await
    }
}

struct Channel {
    incoming: Mutex<mpsc::Receiver<DataChannelEvent>>,
    outgoing: mpsc::Sender<Value>,
}

#[async_trait::async_trait]
impl Transport for Channel {
    async fn close(&self) {
        self.incoming.lock().await.close();
    }

    async fn closed(&self) -> bool {
        self.outgoing.is_closed()
    }
    async fn controls_rtc(&self) -> bool {
        true
    }
    async fn send(&self, frame: &str) -> Result<(), ()> {
        self.outgoing
            .send(serde_json::from_str(frame).unwrap())
            .await
            .map_err(|_| ())
    }
    async fn try_send(&self, frame: &str) -> Result<(), ()> {
        self.outgoing
            .try_send(serde_json::from_str(frame).unwrap())
            .map_err(|_| ())
    }
    async fn poll(&self) -> Option<DataChannelEvent> {
        self.incoming.lock().await.recv().await
    }
}

pub(super) struct Client {
    frames: mpsc::Sender<DataChannelEvent>,
    events: mpsc::Receiver<Value>,
}

pub(super) async fn attach(browser: &mut Browser) -> Client {
    let (frames, incoming) = mpsc::channel(32);
    let (outgoing, events) = mpsc::channel(32);
    browser
        .attach_transport(Arc::new(Channel {
            incoming: Mutex::new(incoming),
            outgoing,
        }))
        .await;
    Client { frames, events }
}

pub(super) async fn connect(browser: &mut Browser) -> Client {
    let client = attach(browser).await;
    client.frames.send(DataChannelEvent::OnOpen).await.unwrap();
    assert!(matches!(
        browser.next_event().await,
        Some(browser::BrowserChannelEvent::Open)
    ));
    browser.opened().await.unwrap();
    client
}

impl Client {
    pub(super) async fn command(&self, event: &str, payload: Value) {
        let frame = json!({"control":true,"event":event,"payload":payload}).to_string();
        self.frames
            .send(DataChannelEvent::OnMessage(RTCDataChannelMessage {
                is_string: true,
                data: frame.as_bytes().into(),
            }))
            .await
            .unwrap();
    }
    pub(super) async fn event(&mut self) -> Value {
        self.events.recv().await.unwrap()
    }
    pub(super) async fn detached(&self) {
        timeout(PROMPT, self.frames.closed()).await.unwrap();
    }
    pub(super) async fn open(&self) {
        self.frames.send(DataChannelEvent::OnOpen).await.unwrap();
    }
    pub(super) async fn close(&self) {
        self.frames.send(DataChannelEvent::OnClose).await.unwrap();
    }
    pub(super) async fn fail_open(&mut self) {
        self.events.close();
        self.frames.send(DataChannelEvent::OnOpen).await.unwrap();
    }
    pub(super) async fn fill(&self, input: &Input) {
        for _ in 0..=input.max_capacity() {
            self.command("response.cancel", json!({})).await;
        }
    }
    pub(super) async fn hang_up(&self) {
        self.command("rtc.close", json!({"reason":"hangup"})).await;
    }
}

pub(super) struct Running {
    commands: mpsc::Sender<ControlCommand>,
    pub(super) output: mpsc::Receiver<ControlEvent>,
    inputs: mpsc::Receiver<Input>,
    task: JoinHandle<Result<String, Error>>,
}

fn fixture_rtc(sender: mpsc::Sender<Input>) -> Rtc {
    Rtc {
        engine: Arc::new(Stalled(sender)),
        registry: Registry::new(Ice::default()),
        network: Network {
            udp: "127.0.0.1:0".parse().unwrap(),
            trace_negotiation: false,
        },
    }
}

impl Running {
    pub(super) fn start(mut session: Session) -> Self {
        let (sender, inputs) = mpsc::channel(1);
        let rtc = fixture_rtc(sender);
        let (commands, mut receiver) = mpsc::channel(32);
        let (output, events) = mpsc::channel(32);
        session.output = output;
        let task = tokio::spawn(async move { session.drive(&rtc, &mut receiver).await });
        Self {
            commands,
            output: events,
            inputs,
            task,
        }
    }
    pub(super) async fn hang_up(&self) {
        self.commands
            .send(ControlCommand::Close("hangup".into()))
            .await
            .unwrap();
    }
    pub(super) async fn expect_hangup(&mut self) {
        assert_eq!(
            timeout(PROMPT, &mut self.task)
                .await
                .expect("hang-up must bypass stalled commands")
                .unwrap()
                .unwrap(),
            "hangup"
        );
    }
    pub(super) async fn barrier(&mut self) {
        self.commands
            .send(ControlCommand::Offer(Default::default()))
            .await
            .unwrap();
        assert!(matches!(
            timeout(PROMPT, self.output.recv()).await.unwrap(),
            Some(ControlEvent::Error {
                code: "command_invalid",
                ..
            })
        ));
    }
    pub(super) async fn fill(&self, input: &Input) {
        for _ in 0..=input.max_capacity() {
            self.commands
                .send(ControlCommand::Conversation(Command::ResponseCancel(
                    Default::default(),
                )))
                .await
                .unwrap();
        }
    }
}

pub(super) async fn data_call() -> (Running, Client, Input) {
    let (mut session, _) = active().await;
    let mut client = connect(&mut session.browser).await;
    let (call, input) = start_conversation(session, &mut client).await;
    (call, client, input)
}

pub(super) async fn start_conversation(session: Session, client: &mut Client) -> (Running, Input) {
    let mut call = Running::start(session);
    assert_eq!(client.event().await["event"], "rtc.session.attached");
    client.command("session.update", json!({})).await;
    let input = call.inputs.recv().await.unwrap();
    (call, input)
}

pub(super) async fn socket_call() -> (Running, Input) {
    let (mut session, _) = active().await;
    session.route = Some(SocketControl::new(ChannelSocket::for_test("setup")));
    start_socket(session).await
}

pub(super) async fn start_socket(session: Session) -> (Running, Input) {
    let mut call = Running::start(session);
    assert!(matches!(
        call.output.recv().await,
        Some(ControlEvent::Attached)
    ));
    call.commands
        .send(ControlCommand::Conversation(Command::SessionUpdate(
            Default::default(),
        )))
        .await
        .unwrap();
    let input = call.inputs.recv().await.unwrap();
    (call, input)
}

#[tokio::test(start_paused = true)]
async fn socket_slot_is_available_before_publishing_closed() {
    let (sender, _inputs) = mpsc::channel(1);
    let (commands, receiver) = mpsc::channel(1);
    let (output, mut events) = mpsc::channel(1);
    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    let attachment = Attachment {
        permit: slots.clone().try_acquire_owned().unwrap(),
        browser_events: true,
        media: true,
        owner: Owner {
            subject: "owner".into(),
        },
    };
    commands
        .try_send(ControlCommand::Close("hangup".into()))
        .unwrap();
    let launch = Launch {
        rtc: Arc::new(fixture_rtc(sender)),
        id: "slot".into(),
        attachment,
        commands: receiver,
        output,
        route: Some(SocketControl::new(ChannelSocket::for_test("setup"))),
    };
    let task = run(launch);
    tokio::pin!(task);
    tokio::select! {
        biased;
        () = &mut task => panic!("closed should be waiting for room behind attached"),
        event = events.recv() => assert!(matches!(event, Some(ControlEvent::Attached))),
    }
    assert_eq!(slots.available_permits(), 1);
    task.await;
    assert!(matches!(events.recv().await, Some(ControlEvent::Closed(_))));
}
