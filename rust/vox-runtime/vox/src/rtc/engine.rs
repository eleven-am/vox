//! Runs the conversation behind an RTC session's bounded command and event queues.

use std::sync::Arc;

use tokio::sync::mpsc;
use vox_stt::SmartTurn;

use crate::{
    conversation::{self, Error, OutputPlayout},
    grpc::wire::{
        converse_client_message::Msg as Command, converse_server_message::Msg as Event,
        ConversationSessionUpdate,
    },
    Vox,
};

#[async_trait::async_trait]
pub(super) trait Engine: Send + Sync {
    async fn run(
        self: Arc<Self>,
        update: ConversationSessionUpdate,
        commands: mpsc::Receiver<Option<Command>>,
        output: mpsc::Sender<Event>,
        playout: Option<Arc<dyn OutputPlayout>>,
    ) -> Result<(), Error>;
}

pub(super) struct Speech {
    pub(super) vox: Arc<Vox>,
    pub(super) smart_turn: SmartTurn,
}

#[async_trait::async_trait]
impl Engine for Speech {
    async fn run(
        self: Arc<Self>,
        update: ConversationSessionUpdate,
        commands: mpsc::Receiver<Option<Command>>,
        output: mpsc::Sender<Event>,
        playout: Option<Arc<dyn OutputPlayout>>,
    ) -> Result<(), Error> {
        conversation::run(
            self.vox.clone(),
            self.smart_turn.clone(),
            update,
            commands,
            output,
            playout,
        )
        .await
    }
}
