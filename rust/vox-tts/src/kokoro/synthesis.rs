//! Kokoro as a [`Synthesizer`]: preparing pieces and rendering them on the
//! resident worker, restarting it once after an interruption.

use std::{io, sync::Arc, time::Duration};

use tokio::{task::JoinHandle, time::timeout};
use vox_runtime::cuda::{
    recovery::{Attempt, Failure, RestartBudget, WorkerState},
    Worker,
};

use super::{
    phonemes::pieces,
    presets::{speaker, DEFAULT, VOICES},
    start_worker, Kokoro, KokoroConfig, KokoroPiece, KOKORO_MODEL, MAX_PCM_SAMPLES, SAMPLE_RATE,
};
use crate::{Capabilities, Error, Pcm, Request, Result, Synthesizer};

const SYNTHESIS_DEADLINE: Duration = Duration::from_secs(10);

/// The resident worker, its restart budget and any restart in progress.
pub(super) struct KokoroWorker {
    config: KokoroConfig,
    process: Option<Worker>,
    recovery: RestartBudget,
    restart: Option<JoinHandle<Result<Worker>>>,
}

impl KokoroWorker {
    async fn install_restart(&mut self, ready: bool) -> Result<()> {
        if let Some(restart) = self
            .restart
            .take_if(|restart| restart.is_finished() || ready)
        {
            let process = restart
                .await
                .map_err(|error| {
                    Error::WorkerUnavailable(format!("Kokoro restart stopped: {error}"))
                })?
                .map_err(|error| {
                    Error::WorkerUnavailable(format!("Kokoro could not restart: {error}"))
                })?;
            self.process = Some(process);
        }
        if self.restart.is_some() {
            return Err(Error::WorkerInterrupted(
                "Kokoro is restarting; retry after recovery".into(),
            ));
        }
        if self.process.is_none() {
            return Err(Error::Closed);
        }
        Ok(())
    }

    pub(super) fn new(config: KokoroConfig, process: Worker) -> Self {
        Self {
            config,
            process: Some(process),
            recovery: RestartBudget::default(),
            restart: None,
        }
    }
}

impl Drop for KokoroWorker {
    fn drop(&mut self) {
        if let Some(restart) = self.restart.take() {
            restart.abort();
        }
    }
}

impl Synthesizer for Kokoro {
    type Prepared = KokoroPiece;

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            model: KOKORO_MODEL,
            sample_rate: SAMPLE_RATE,
            presets: VOICES.as_slice(),
            default_voice: Some(DEFAULT),
            reference_voice: false,
        }
    }

    fn validate(&self, request: &Request) -> Result<()> {
        if !request.generation.is_default() {
            return Err(Error::Unsupported(
                "Kokoro does not accept synthesis parameters",
            ));
        }
        speaker(request).map(|_| ())
    }

    async fn prepare(&self, text: String, request: Arc<Request>) -> Result<Vec<Self::Prepared>> {
        let mut state = self.worker.lock().await;
        let ready = *self.ready.borrow() == WorkerState::Ready;
        state.install_restart(ready).await?;
        drop(state);
        let (speaker, language) = speaker(&request)?;
        pieces(&text, speaker, language, request.speed).await
    }

    async fn synthesize(&self, chunk: Self::Prepared) -> Result<Pcm> {
        self.render_piece(chunk, Attempt::Initial).await
    }
}

impl Kokoro {
    pub(crate) async fn render_piece(&self, chunk: KokoroPiece, attempt: Attempt) -> Result<Pcm> {
        let piece = SynthesisPiece::from(&chunk);
        let mut payload =
            serde_json::to_vec(&chunk).map_err(|error| Error::Model(error.to_string()))?;
        payload.push(b'\n');
        let mut state = self.worker.lock().await;
        let ready = *self.ready.borrow() == WorkerState::Ready;
        state.install_restart(ready).await?;
        let worker = state.process.as_mut().ok_or(Error::Closed)?;
        let output = timeout(
            SYNTHESIS_DEADLINE,
            worker.request_audio(&payload, MAX_PCM_SAMPLES),
        )
        .await;
        let failure = match output {
            Ok(Ok(samples)) if Pcm::valid_samples(&samples, MAX_PCM_SAMPLES) => {
                state.recovery.succeeded();
                return Ok(Pcm {
                    samples: samples
                        .into_iter()
                        .map(|sample| sample.clamp(-1.0, 1.0))
                        .collect(),
                    sample_rate: SAMPLE_RATE,
                });
            }
            Ok(Ok(_)) => Failure::Broken(io::Error::other("returned invalid audio")),
            Ok(Err(error)) => Failure::classify(error),
            Err(_) => Failure::Interrupted(io::Error::new(
                io::ErrorKind::TimedOut,
                "exceeded the synthesis deadline",
            )),
        };
        let error = match &failure {
            Failure::Rejected(reason) => return Err(Error::Rejected(reason.clone())),
            Failure::Interrupted(error) | Failure::Broken(error) => error.to_string(),
        };
        self.ready.send_replace(WorkerState::Restarting);
        let reaped = match state.process.take() {
            Some(mut worker) => worker.stop_and_reap().await,
            None => false,
        };
        let reason = format!("{piece}: {error}");
        let restart = match attempt {
            Attempt::Initial => state.recovery.allows_restart(&failure, reaped),
            Attempt::Replay => state.recovery.after_replay(&failure, reaped),
        };
        if restart {
            let config = state.config.clone();
            let ready = self.ready.clone();
            let presence = self.presence.clone();
            state.restart = Some(tokio::spawn(async move {
                WorkerState::report(&ready, start_worker(&config, &presence).await)
            }));
            return Err(Error::WorkerInterrupted(reason));
        }
        self.ready.send_replace(WorkerState::Failed);
        if !reaped {
            return Err(Error::Model(format!(
                "{reason}; worker termination was not confirmed"
            )));
        }
        Err(Error::Model(reason))
    }
}

struct SynthesisPiece {
    codepoints: usize,
    speaker: i32,
    speed: f32,
}

impl From<&KokoroPiece> for SynthesisPiece {
    fn from(piece: &KokoroPiece) -> Self {
        Self {
            codepoints: piece.phonemes.chars().count(),
            speaker: piece.speaker,
            speed: piece.speed,
        }
    }
}

impl std::fmt::Display for SynthesisPiece {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "Kokoro piece ({} codepoints, speaker {}, speed {})",
            self.codepoints, self.speaker, self.speed
        )
    }
}
