//! Kokoro as a [`Synthesizer`]: preparing pieces and rendering them on the
//! resident worker, restarting it once after an interruption.

use std::{io, sync::Arc, time::Duration};

use tokio::{task::JoinHandle, time::timeout};
use vox_runtime::cuda::{
    recovery::{Attempt, Failure, Recovery},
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
    recovery: Recovery,
    restart: Option<JoinHandle<Result<Worker>>>,
}

impl KokoroWorker {
    async fn install_restart(&mut self) -> Result<()> {
        if let Some(restart) = self
            .restart
            .take_if(|restart| restart.is_finished() || self.recovery.is_ready())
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

    pub(super) fn new(config: KokoroConfig, process: Worker, recovery: Recovery) -> Self {
        Self {
            config,
            process: Some(process),
            recovery,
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
        state.install_restart().await?;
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
        state.install_restart().await?;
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
        let reason = format!("{piece}: {error}");
        let worker = state.process.take().ok_or(Error::Closed)?;
        let replacement = state
            .recovery
            .replacement(worker, &failure, attempt)
            .await
            .map_err(|cause| Error::Model(format!("{reason}; {cause}")))?;
        let Some(replacement) = replacement else {
            return Err(Error::Model(reason));
        };
        let config = state.config.clone();
        let presence = self.presence.clone();
        state.restart =
            Some(replacement.start(async move { start_worker(&config, &presence).await }));
        Err(Error::WorkerInterrupted(reason))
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
