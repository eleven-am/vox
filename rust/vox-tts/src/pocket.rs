use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use serde::{Deserialize, Serialize};
use sherpa_onnx::Wave;
use tokio::{sync::Mutex, time::timeout};
use unicode_segmentation::UnicodeSegmentation;
use vox_runtime::cuda::Worker;

use crate::text::valid_chunk;
use crate::worker_support::{valid_pcm, TransportRecovery};
use crate::{Capabilities, Error, Pcm, ReferenceVoice, Request, Result, Synthesizer, Voice};

pub const POCKET_MODEL: &str = "pocket-tts:1.0";

pub(crate) const SAMPLE_RATE: u32 = 24_000;
pub(crate) const MAX_PCM_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
pub(crate) const MAX_REFERENCE_SECONDS: usize = 3;
const MIN_REFERENCE_SECONDS: usize = 1;
const MAX_REFERENCE_RATE: u32 = 48_000;
const MAX_REFERENCE_WAV_BYTES: u64 = 512 * 1024;
const INITIALIZATION_DEADLINE: Duration = Duration::from_secs(180);
const SYNTHESIS_DEADLINE: Duration = Duration::from_secs(30);

#[derive(Clone)]
pub struct PocketConfig {
    pub cuda_worker: PathBuf,
    pub model_directory: PathBuf,
    pub cuda_device: u32,
}

pub struct Pocket {
    worker: Mutex<PocketWorker>,
}

struct PocketWorker {
    config: PocketConfig,
    process: Option<Worker>,
    recovery: TransportRecovery,
    replacement_pending: bool,
}

impl Pocket {
    pub const MAX_REFERENCE_BYTES: usize = MAX_REFERENCE_WAV_BYTES as usize;
    pub const MAX_REFERENCE_SAMPLES: usize = MAX_REFERENCE_SECONDS * MAX_REFERENCE_RATE as usize;

    pub fn validate_reference(reference: &ReferenceVoice) -> Result<()> {
        validate_reference(reference)
    }

    pub fn new(config: PocketConfig) -> Result<Self> {
        if config.cuda_worker.as_os_str().is_empty()
            || config.model_directory.as_os_str().is_empty()
        {
            return Err(Error::Invalid("Pocket paths cannot be empty"));
        }
        Ok(Self {
            worker: Mutex::new(PocketWorker {
                config,
                process: None,
                recovery: TransportRecovery::default(),
                replacement_pending: false,
            }),
        })
    }

    pub fn read_reference(path: &Path) -> Result<ReferenceVoice> {
        let metadata = fs::symlink_metadata(path).map_err(|error| {
            Error::Model(format!("could not inspect Pocket reference WAV: {error}"))
        })?;
        if !metadata.file_type().is_file() || metadata.len() > MAX_REFERENCE_WAV_BYTES {
            return Err(Error::Invalid(
                "Pocket reference WAV must be a regular file no larger than 512 KiB",
            ));
        }
        let filename = path
            .to_str()
            .ok_or(Error::Invalid("reference path is not valid Unicode"))?;
        let wave = Wave::read(filename)
            .ok_or_else(|| Error::Model("could not read Pocket reference WAV".into()))?;
        let reference = ReferenceVoice {
            samples: Arc::from(wave.samples().to_vec()),
            sample_rate: wave
                .sample_rate()
                .try_into()
                .map_err(|_| Error::Invalid("Pocket reference has an invalid sample rate"))?,
            transcript: None,
        };
        validate_reference(&reference)?;
        Ok(reference)
    }
}

pub fn pocket_capabilities() -> Capabilities {
    Capabilities {
        model: POCKET_MODEL,
        sample_rate: SAMPLE_RATE,
        presets: &[],
        default_voice: None,
        reference_voice: true,
    }
}

pub struct PocketPiece {
    text: String,
    speed: f32,
    reference: ReferenceVoice,
}

#[derive(Deserialize, Serialize)]
struct PocketCommand {
    text: String,
    speed: f32,
    reference_sample_rate: u32,
    reference_samples: usize,
}

impl Synthesizer for Pocket {
    type Prepared = PocketPiece;

    fn capabilities(&self) -> Capabilities {
        pocket_capabilities()
    }

    fn validate(&self, request: &Request) -> Result<()> {
        pocket_reference(request).map(|_| ())
    }

    async fn prepare(&self, text: String, request: Arc<Request>) -> Result<Vec<Self::Prepared>> {
        if !valid_chunk(&text) {
            return Err(Error::Invalid("Pocket text piece exceeds its input limit"));
        }
        let reference = pocket_reference(&request)?.clone();
        Ok(vec![PocketPiece {
            text,
            speed: request.speed,
            reference,
        }])
    }

    async fn synthesize(&self, piece: Self::Prepared) -> Result<Pcm> {
        synthesize_owned(&self.worker, piece).await
    }
}

fn pocket_reference(request: &Request) -> Result<&ReferenceVoice> {
    if request
        .language
        .as_ref()
        .is_some_and(|language| !language.eq_ignore_ascii_case("en"))
    {
        return Err(Error::Unsupported("Pocket supports English text only"));
    }
    let Voice::Reference(reference) = &request.voice else {
        return Err(Error::Unsupported(
            "Pocket requires an explicitly configured reference voice",
        ));
    };
    validate_reference(reference)?;
    Ok(reference)
}

fn validate_reference(reference: &ReferenceVoice) -> Result<()> {
    if !(8_000..=MAX_REFERENCE_RATE).contains(&reference.sample_rate) {
        return Err(Error::Invalid(
            "Pocket requires one to three seconds of finite, audible reference audio without a transcript",
        ));
    }
    let minimum = reference.sample_rate as usize * MIN_REFERENCE_SECONDS;
    let maximum = reference.sample_rate as usize * MAX_REFERENCE_SECONDS;
    if !(minimum..=maximum).contains(&reference.samples.len())
        || reference.transcript.is_some()
        || reference
            .samples
            .iter()
            .any(|sample| !sample.is_finite() || sample.abs() > 1.0)
        || !reference.samples.iter().any(|sample| sample.abs() > 0.0001)
    {
        return Err(Error::Invalid(
            "Pocket requires one to three seconds of finite, audible reference audio without a transcript",
        ));
    }
    Ok(())
}

async fn synthesize_owned(worker: &Mutex<PocketWorker>, piece: PocketPiece) -> Result<Pcm> {
    let payload = encode_request(&piece)?;
    let description = SynthesisPiece::from(&piece);
    let mut state = worker.lock().await;
    let initializing = state.process.is_none();
    if initializing {
        match start_worker(&state.config).await {
            Ok(process) => {
                state.process = Some(process);
                state.replacement_pending = false;
            }
            Err(error) if state.replacement_pending => {
                return Err(Error::Model(format!(
                    "Pocket recovery could not start: {error}"
                )))
            }
            Err(error) => return Err(Error::WorkerUnavailable(error.to_string())),
        }
    }
    let output = timeout(
        if initializing {
            INITIALIZATION_DEADLINE
        } else {
            SYNTHESIS_DEADLINE
        },
        state
            .process
            .as_mut()
            .unwrap()
            .request_audio(&payload, MAX_PCM_SAMPLES),
    )
    .await;
    let (error, transport_closed) = match output {
        Ok(Ok(samples)) if valid_pcm(&samples, MAX_PCM_SAMPLES) => {
            return Ok(Pcm {
                samples: samples
                    .into_iter()
                    .map(|sample| sample.clamp(-1.0, 1.0))
                    .collect(),
                sample_rate: SAMPLE_RATE,
            });
        }
        Ok(Ok(_)) => ("returned invalid audio".into(), false),
        Ok(Err(error)) => (
            error.to_string(),
            matches!(
                error.kind(),
                io::ErrorKind::UnexpectedEof | io::ErrorKind::BrokenPipe
            ),
        ),
        Err(_) => ("exceeded the synthesis deadline".into(), false),
    };
    let reaped = match state.process.take() {
        Some(mut process) => process.stop_and_reap().await,
        None => false,
    };
    let reason = format!("{description}: {error}");
    if state.recovery.allow_restart(transport_closed && reaped) {
        state.replacement_pending = true;
        Err(Error::WorkerInterrupted(reason))
    } else if !reaped {
        Err(Error::Model(format!(
            "{reason}; worker termination was not confirmed"
        )))
    } else {
        Err(Error::Model(reason))
    }
}

async fn start_worker(config: &PocketConfig) -> io::Result<Worker> {
    Worker::start(
        &config.cuda_worker,
        vec![
            config.model_directory.clone().into_os_string(),
            config.cuda_device.to_string().into(),
        ],
    )
    .await
}

fn encode_request(piece: &PocketPiece) -> Result<Vec<u8>> {
    let command = PocketCommand {
        text: piece.text.clone(),
        speed: piece.speed,
        reference_sample_rate: piece.reference.sample_rate,
        reference_samples: piece.reference.samples.len(),
    };
    let mut payload =
        serde_json::to_vec(&command).map_err(|error| Error::Model(error.to_string()))?;
    payload.push(b'\n');
    payload.extend(
        piece
            .reference
            .samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes()),
    );
    Ok(payload)
}

struct SynthesisPiece {
    graphemes: usize,
    reference_samples: usize,
    speed: f32,
}

impl From<&PocketPiece> for SynthesisPiece {
    fn from(piece: &PocketPiece) -> Self {
        Self {
            graphemes: piece.text.graphemes(true).count(),
            reference_samples: piece.reference.samples.len(),
            speed: piece.speed,
        }
    }
}

impl std::fmt::Display for SynthesisPiece {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "Pocket piece ({} graphemes, {} reference samples, speed {})",
            self.graphemes, self.reference_samples, self.speed
        )
    }
}

#[path = "pocket_worker.rs"]
mod worker;

#[doc(hidden)]
pub use worker::run_pocket_worker;

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::{
        fs,
        os::unix::fs::PermissionsExt,
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;

    fn request(reference: ReferenceVoice) -> Request {
        Request {
            usage: crate::Usage::Reply,
            voice: Voice::Reference(reference),
            speed: 1.0,
            language: Some("en".into()),
        }
    }

    fn reference(seconds: usize) -> ReferenceVoice {
        ReferenceVoice {
            samples: Arc::from(vec![0.1; 16_000 * seconds]),
            sample_rate: 16_000,
            transcript: None,
        }
    }

    #[test]
    fn public_contract_requires_a_bounded_explicit_reference() {
        assert_eq!(pocket_capabilities().model, POCKET_MODEL);
        assert!(pocket_capabilities().reference_voice);
        let adapter = Pocket::new(PocketConfig {
            cuda_worker: "worker".into(),
            model_directory: "model".into(),
            cuda_device: 0,
        })
        .unwrap();
        assert!(adapter.validate(&request(reference(1))).is_ok());
        let mut invalid = request(reference(4));
        assert!(matches!(adapter.validate(&invalid), Err(Error::Invalid(_))));
        invalid.voice = Voice::Default;
        assert!(matches!(
            adapter.validate(&invalid),
            Err(Error::Unsupported(_))
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancelled_stream_finishes_worker_exchange_before_next_request() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "vox-pocket-cancellation-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir(&directory).unwrap();
        let executable = directory.join("worker.sh");
        fs::write(
            &executable,
            r#"#!/bin/sh
printf x >> "$1/starts"
printf '%s\n' 'vox: cuda startup complete' >&2
printf '%s\n' '{"status":"ready"}'
request=0
while IFS= read -r header; do
    dd bs=1 count=64000 of=/dev/null 2>/dev/null || exit 1
    request=$((request + 1))
    : > "$1/request-$request"
    sleep 1
    printf '%s\n' '{"status":"output","output":2}'
    printf '\000\000\000\077\000\000\000\077'
done
"#,
        )
        .unwrap();
        let mut permissions = fs::metadata(&executable).unwrap().permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(&executable, permissions).unwrap();

        let gpu = vox_runtime::Gpu::start().unwrap();
        let adapter = Pocket::new(PocketConfig {
            cuda_worker: executable,
            model_directory: directory.clone(),
            cuda_device: 0,
        })
        .unwrap();
        let tts = crate::Tts::new(gpu, adapter).unwrap();
        let first = tts
            .from_text(request(reference(1)), "first request".into())
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            while !directory.join("request-1").exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        drop(first);

        let mut second = tts
            .from_text(request(reference(1)), "second request".into())
            .unwrap();
        let mut completed = false;
        tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(event) = second.next_event().await.unwrap() {
                completed |= matches!(event, crate::Event::Completed { .. });
            }
        })
        .await
        .unwrap();
        assert!(completed);
        assert!(directory.join("request-2").exists());
        assert_eq!(fs::read(directory.join("starts")).unwrap(), b"x");

        tts.shutdown();
        fs::remove_dir_all(directory).unwrap();
    }
}
