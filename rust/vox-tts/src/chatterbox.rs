use std::{io, path::PathBuf, sync::Arc, time::Duration};

use tokio::{sync::Mutex, time::timeout};
use vox_runtime::cuda::{
    reference::{encode_reference_request, validate_reference},
    Worker,
};

use crate::{
    text::valid_chunk,
    worker_support::{model_error, valid_pcm, TransportRecovery},
    Capabilities, Error, Pcm, ReferenceVoice, Request, Result, Synthesizer, Voice,
};

pub const CHATTERBOX_MODEL: &str = "chatterbox-tts-turbo:0.1.7";
const SAMPLE_RATE: u32 = 24_000;
const MAX_SAMPLES: usize = 90 * SAMPLE_RATE as usize;
const SYNTHESIS_DEADLINE: Duration = Duration::from_secs(30);

#[derive(Clone)]
pub struct ChatterboxConfig {
    pub cuda_worker: PathBuf,
    pub model_directory: PathBuf,
    pub cuda_device: u32,
}

pub struct Chatterbox {
    worker: Mutex<ChatterboxWorker>,
}

struct ChatterboxWorker {
    config: ChatterboxConfig,
    process: Option<Worker>,
    recovery: TransportRecovery,
}

pub struct ChatterboxPhrase {
    text: String,
    speed: f32,
    reference: ReferenceVoice,
}

impl Chatterbox {
    pub fn new(config: ChatterboxConfig) -> Result<Self> {
        if config.cuda_worker.as_os_str().is_empty()
            || config.model_directory.as_os_str().is_empty()
        {
            return Err(Error::Invalid(
                "Chatterbox worker and model paths are required",
            ));
        }
        Ok(Self {
            worker: Mutex::new(ChatterboxWorker {
                config,
                process: None,
                recovery: TransportRecovery::default(),
            }),
        })
    }
}

impl Synthesizer for Chatterbox {
    type Prepared = ChatterboxPhrase;

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            model: CHATTERBOX_MODEL,
            sample_rate: SAMPLE_RATE,
            presets: &[],
            default_voice: None,
            reference_voice: true,
        }
    }

    fn validate(&self, request: &Request) -> Result<()> {
        if request
            .language
            .as_deref()
            .is_some_and(|language| !language.eq_ignore_ascii_case("en"))
        {
            return Err(Error::Unsupported(
                "Chatterbox Turbo supports English text only",
            ));
        }
        let reference = reference_voice(request)?;
        if reference.transcript.is_some() {
            return Err(Error::Unsupported(
                "Chatterbox Turbo does not accept a reference transcript",
            ));
        }
        validate_reference(reference.sample_rate, &reference.samples).map_err(|_| {
            Error::Invalid(
                "Chatterbox Turbo requires 1–3 seconds of audible reference audio at 8–48 kHz",
            )
        })
    }

    async fn prepare(&self, text: String, request: Arc<Request>) -> Result<Vec<Self::Prepared>> {
        if !valid_chunk(&text) {
            return Err(Error::Invalid(
                "Chatterbox text piece exceeds its input limit",
            ));
        }
        let reference = reference_voice(&request)?;
        Ok(vec![ChatterboxPhrase {
            text,
            speed: request.speed,
            reference: reference.clone(),
        }])
    }

    async fn synthesize(&self, phrase: Self::Prepared) -> Result<Pcm> {
        let payload = encode_reference_request(
            phrase.text,
            phrase.speed,
            phrase.reference.sample_rate,
            &phrase.reference.samples,
        )
        .map_err(model_error)?;
        let mut worker = self.worker.lock().await;
        worker.synthesize(&payload).await
    }
}

fn reference_voice(request: &Request) -> Result<&ReferenceVoice> {
    match &request.voice {
        Voice::Reference(reference) => Ok(reference),
        _ => Err(Error::Unsupported(
            "Chatterbox Turbo requires a reference voice",
        )),
    }
}

impl ChatterboxWorker {
    async fn ensure_started(&mut self) -> Result<()> {
        if self.process.is_none() {
            self.process = Some(
                Worker::start(
                    &self.config.cuda_worker,
                    vec![
                        self.config.model_directory.clone().into_os_string(),
                        self.config.cuda_device.to_string().into(),
                    ],
                )
                .await
                .map_err(|error| Error::Model(format!("Chatterbox startup: {error}")))?,
            );
        }
        Ok(())
    }

    async fn synthesize(&mut self, payload: &[u8]) -> Result<Pcm> {
        self.ensure_started().await?;
        let Some(process) = self.process.as_mut() else {
            return Err(Error::WorkerInterrupted(
                "Chatterbox worker is restarting".into(),
            ));
        };
        let failure = match timeout(
            SYNTHESIS_DEADLINE,
            process.request_audio(payload, MAX_SAMPLES),
        )
        .await
        {
            Ok(Ok(mut samples)) if valid_pcm(&samples, MAX_SAMPLES) => {
                for sample in &mut samples {
                    *sample = sample.clamp(-1.0, 1.0);
                }
                return Ok(Pcm {
                    samples,
                    sample_rate: SAMPLE_RATE,
                });
            }
            Ok(Ok(_)) => io::Error::other("Chatterbox returned invalid audio"),
            Ok(Err(error)) => error,
            Err(_) => io::Error::new(
                io::ErrorKind::TimedOut,
                "Chatterbox exceeded the synthesis deadline",
            ),
        };
        let closed = matches!(
            failure.kind(),
            io::ErrorKind::UnexpectedEof | io::ErrorKind::BrokenPipe | io::ErrorKind::TimedOut
        );
        let reaped = process.stop_and_reap().await;
        self.process = None;
        if self.recovery.allow_restart(closed && reaped) {
            Err(Error::WorkerInterrupted(failure.to_string()))
        } else if !reaped {
            Err(Error::Model(format!(
                "{failure}; Chatterbox worker termination was not confirmed"
            )))
        } else {
            Err(model_error(failure))
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::{fs, os::unix::fs::PermissionsExt};

    use super::*;

    #[tokio::test]
    async fn cancellation_does_not_desynchronize_the_next_voice_request() {
        let directory = tempfile::tempdir().unwrap();
        let worker = directory.path().join("worker");
        fs::write(
            &worker,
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
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
        let tts = crate::Tts::new(
            vox_runtime::Gpu::start().unwrap(),
            Chatterbox::new(ChatterboxConfig {
                cuda_worker: worker,
                model_directory: directory.path().into(),
                cuda_device: 0,
            })
            .unwrap(),
        )
        .unwrap();
        let request = Request {
            usage: crate::Usage::Reply,
            voice: Voice::Reference(ReferenceVoice {
                samples: Arc::from(vec![0.1; 16_000]),
                sample_rate: 16_000,
                transcript: None,
            }),
            speed: 1.0,
            language: Some("en".into()),
        };
        let first = tts
            .from_text(request.clone(), "First request.".into())
            .unwrap();
        timeout(Duration::from_secs(8), async {
            while !directory.path().join("request-1").exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        drop(first);
        let mut second = tts.from_text(request, "Second request.".into()).unwrap();
        let completed = timeout(Duration::from_secs(8), async {
            while let Some(event) = second.next_event().await.unwrap() {
                if matches!(event, crate::Event::Completed { .. }) {
                    return true;
                }
            }
            false
        })
        .await
        .unwrap();
        assert!(completed);
        assert!(directory.path().join("request-2").exists());
        assert_eq!(fs::read(directory.path().join("starts")).unwrap(), b"x");
        tts.shutdown();
    }
}
