//! Ordered admission to the conversation without blocking peer control.

use std::{collections::VecDeque, future::pending, time::Duration};

use tokio::{
    sync::mpsc::{self, error::TrySendError},
    time::{sleep_until, Instant},
};

use crate::{conversation::Error, grpc::wire::converse_client_message::Msg as Command};

pub(super) const BACKLOG_CAPACITY: usize = 16;
pub(super) const COMMAND_TIMEOUT: Duration = Duration::from_secs(2);

struct Waiting {
    command: Command,
    deadline: Instant,
}

/// Commands waiting for space retain their original deadline across select iterations.
#[derive(Default)]
pub(super) struct Backlog(VecDeque<Waiting>);

impl Backlog {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Sends immediately only if the command cannot overtake an earlier one.
    pub(super) fn submit(
        &mut self,
        input: &mpsc::Sender<Option<Command>>,
        command: Command,
    ) -> Result<(), Error> {
        if self.0.len() >= BACKLOG_CAPACITY {
            return Err(Error::Busy("RTC conversation queue full".into()));
        }
        if self.is_empty() {
            match input.try_reserve() {
                Ok(permit) => {
                    permit.send(Some(command));
                    return Ok(());
                }
                Err(TrySendError::Full(())) => (),
                Err(TrySendError::Closed(())) => {
                    return Err(Error::Closed("RTC conversation closed".into()))
                }
            }
        }
        self.0.push_back(Waiting {
            command,
            deadline: Instant::now() + COMMAND_TIMEOUT,
        });
        Ok(())
    }

    /// Removes the front command only after a permit, closure or expiry.
    pub(super) async fn forward(
        &mut self,
        input: Option<&mpsc::Sender<Option<Command>>>,
    ) -> Result<(), Error> {
        let (Some(front), Some(input)) = (self.0.front(), input) else {
            return pending().await;
        };
        let result = tokio::select! {
            biased;
            () = sleep_until(front.deadline) => Err(Error::Deadline("RTC conversation queue stalled".into())),
            permit = input.reserve() => permit.map_err(|_| Error::Closed("RTC conversation closed".into())),
        };
        let waiting = self
            .0
            .pop_front()
            .ok_or_else(|| Error::Internal("Lost queued conversation command".into()))?;
        result?.send(Some(waiting.command));
        Ok(())
    }
}
