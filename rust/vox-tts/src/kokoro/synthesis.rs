//! Kokoro as a [`Synthesizer`]: preparing pieces and rendering them on the
//! resident worker, restarting it once after an interruption.

use std::{io, sync::Arc, time::Duration};

use tokio::time::timeout;
use vox_runtime::cuda::recovery::{Failure, Submission, Unavailable};

use super::{
    phonemes::pieces,
    presets::{speaker, DEFAULT, VOICES},
    start_worker, Kokoro, KokoroPiece, KOKORO_MODEL, MAX_PCM_SAMPLES, SAMPLE_RATE,
};
use crate::{Capabilities, Error, Pcm, Request, Result, Synthesizer};

const SYNTHESIS_DEADLINE: Duration = Duration::from_secs(10);

fn unavailable(error: Unavailable) -> Error {
    match error {
        Unavailable::Restarting => {
            Error::WorkerInterrupted("Kokoro is restarting; retry after recovery".into())
        }
        Unavailable::Startup(reason) => {
            Error::WorkerUnavailable(format!("Kokoro could not restart: {reason}"))
        }
        Unavailable::Stopped(reason) => {
            Error::WorkerUnavailable(format!("Kokoro restart stopped: {reason}"))
        }
        Unavailable::Closed => Error::Closed,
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
        state.serving_worker().await.map_err(unavailable)?;
        drop(state);
        let (speaker, language) = speaker(&request)?;
        pieces(&text, speaker, language, request.speed).await
    }

    async fn synthesize(&self, chunk: Self::Prepared) -> Result<Pcm> {
        self.render_piece(Submission::new(chunk)).await
    }
}

impl Kokoro {
    pub(crate) async fn render_piece(&self, submission: Submission<KokoroPiece>) -> Result<Pcm> {
        let chunk = submission.input;
        let piece = SynthesisPiece::from(&chunk);
        let mut payload =
            serde_json::to_vec(&chunk).map_err(|error| Error::Model(error.to_string()))?;
        payload.push(b'\n');
        let mut state = self.worker.lock().await;
        let worker = state.serving_worker().await.map_err(unavailable)?;
        let output = timeout(
            SYNTHESIS_DEADLINE,
            worker.request_audio(&payload, MAX_PCM_SAMPLES),
        )
        .await;
        let failure = match output {
            Ok(Ok(samples)) if Pcm::valid_samples(&samples, MAX_PCM_SAMPLES) => {
                state.succeeded();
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
        let config = self.config.clone();
        let presence = self.presence.clone();
        let restarting = submission
            .replacement
            .start(&mut state, &failure, async move {
                start_worker(&config, &presence).await
            })
            .await
            .map_err(|cause| Error::Model(format!("{reason}; {cause}")))?;
        if restarting {
            Err(Error::WorkerInterrupted(reason))
        } else {
            Err(Error::Model(reason))
        }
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
