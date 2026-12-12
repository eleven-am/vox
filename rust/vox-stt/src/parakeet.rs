use std::{io, sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use tokio::{
    sync::{watch, Mutex},
    task::JoinHandle,
    time::timeout,
};
use vox_runtime::cuda::Worker;

use crate::{Config, Error, Result};

const DECODE_DEADLINE: Duration = Duration::from_secs(20);

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Recognition {
    pub text: String,
    pub tokens: Vec<String>,
    pub offsets: Vec<u32>,
}

pub(crate) struct CudaWorker {
    connection: Arc<Mutex<Connection>>,
    ready: watch::Sender<bool>,
}

struct Connection {
    config: Config,
    worker: Option<Worker>,
    restart: Option<JoinHandle<Result<Worker>>>,
    recovered: bool,
}

impl CudaWorker {
    pub async fn start(config: &Config) -> Result<Self> {
        let worker = start_worker(config).await?;
        Ok(Self {
            connection: Arc::new(Mutex::new(Connection {
                config: config.clone(),
                worker: Some(worker),
                restart: None,
                recovered: false,
            })),
            ready: watch::channel(true).0,
        })
    }

    pub fn readiness(&self) -> DecoderReadiness {
        DecoderReadiness(self.ready.subscribe())
    }

    pub fn recognize(
        &self,
        audio: Vec<f32>,
    ) -> impl std::future::Future<Output = Result<Recognition>> + Send + 'static {
        let connection = Arc::clone(&self.connection);
        let ready = self.ready.clone();
        async move {
            let samples = audio.len();
            let mut payload = Vec::with_capacity(4 + samples * 4);
            payload.extend((samples as u32).to_le_bytes());
            payload.extend(audio.into_iter().flat_map(f32::to_le_bytes));
            let mut state = connection.lock().await;
            state.recognize(&payload, samples, &ready).await
        }
    }
}

#[derive(Clone)]
pub(crate) struct DecoderReadiness(watch::Receiver<bool>);

impl DecoderReadiness {
    pub fn is_ready(&self) -> bool {
        *self.0.borrow()
    }

    pub async fn wait_until_ready(mut self) -> Result<()> {
        self.0
            .wait_for(|ready| *ready)
            .await
            .map_err(|_| Error::Closed)?;
        Ok(())
    }
}

async fn start_worker(config: &Config) -> Result<Worker> {
    Worker::start(
        &config.cuda_worker,
        vec![
            config.parakeet_directory.clone().into_os_string(),
            config.cuda_warmup_wav.clone().into_os_string(),
            config.cuda_device.to_string().into(),
        ],
    )
    .await
    .map_err(|error| Error::Model(error.to_string()))
}

impl Connection {
    async fn recognize(
        &mut self,
        payload: &[u8],
        samples: usize,
        ready: &watch::Sender<bool>,
    ) -> Result<Recognition> {
        if self
            .restart
            .as_ref()
            .is_some_and(|restart| restart.is_finished() || *ready.borrow())
        {
            let restart = self.restart.take().unwrap();
            self.worker = Some(
                restart
                    .await
                    .map_err(|error| Error::Model(error.to_string()))??,
            );
        }
        if self.restart.is_some() {
            return Err(Error::WorkerInterrupted("Parakeet is recovering".into()));
        }
        let Some(worker) = self.worker.as_mut() else {
            return Err(Error::Closed);
        };
        let failure = match timeout(DECODE_DEADLINE, worker.request::<Recognition>(payload)).await {
            Ok(Ok(result)) if valid_result(&result, samples) => {
                ready.send_replace(true);
                return Ok(result);
            }
            Ok(Ok(_)) => io::Error::other("CUDA worker sent an invalid transcript reply"),
            Ok(Err(error)) => error,
            Err(_) => io::Error::new(io::ErrorKind::TimedOut, "CUDA decode exceeded its deadline"),
        };
        ready.send_replace(false);
        let reaped = worker.stop_and_reap().await;
        self.worker.take();
        if reaped
            && !self.recovered
            && matches!(
                failure.kind(),
                io::ErrorKind::UnexpectedEof | io::ErrorKind::BrokenPipe | io::ErrorKind::TimedOut
            )
        {
            self.recovered = true;
            let config = self.config.clone();
            let ready = ready.clone();
            self.restart = Some(tokio::spawn(async move {
                let worker = start_worker(&config).await?;
                ready.send_replace(true);
                Ok(worker)
            }));
            return Err(Error::WorkerInterrupted(failure.to_string()));
        }
        if !reaped {
            return Err(Error::Model(format!(
                "{failure}; Parakeet worker termination was not confirmed"
            )));
        }
        Err(Error::Model(failure.to_string()))
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        if let Some(restart) = self.restart.take() {
            restart.abort();
        }
    }
}
fn valid_result(result: &Recognition, samples: usize) -> bool {
    result.tokens.len() == result.offsets.len()
        && result.offsets.windows(2).all(|pair| pair[0] <= pair[1])
        && result
            .offsets
            .last()
            .is_none_or(|last| *last as usize <= samples)
}

#[path = "parakeet_runtime.rs"]
mod runtime;

#[doc(hidden)]
pub use runtime::run_cuda_worker;

#[cfg(all(test, unix))]
mod tests {
    use std::{fs, os::unix::fs::PermissionsExt};

    use super::*;
    use crate::{
        scheduler::{Scheduler, Work},
        Limits,
    };

    #[tokio::test]
    async fn a_reaped_decoder_exit_does_not_close_stt() {
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("decoder");
        fs::write(&script, r#"#!/bin/sh
if [ ! -e "$1/started" ]; then
    : > "$1/started"
    printf '%s\n' 'vox: cuda startup complete' >&2
    printf '%s\n' '{"status":"ready"}'
    dd bs=1 count=8 of=/dev/null 2>/dev/null
    exit 1
fi
while [ ! -e "$1/allow-recovery" ]; do
    sleep 0.02
done
printf '%s\n' 'vox: cuda startup complete' >&2
printf '%s\n' '{"status":"ready"}'
while dd bs=1 count=8 of=/dev/null 2>/dev/null; do
    printf '%s\n' '{"status":"output","output":{"text":"recovered","tokens":[],"offsets":[]}}' || exit 0
    sleep 1
done
"#).unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
        let config = Config {
            cuda_worker: script,
            cuda_device: 0,
            parakeet_directory: directory.path().into(),
            silero_model: directory.path().into(),
            cuda_warmup_wav: directory.path().into(),
            limits: Limits::default(),
        };
        let gpu = vox_runtime::Gpu::start().unwrap();
        let worker = gpu
            .prepare(vox_runtime::Engine::Recognition, async move {
                CudaWorker::start(&config).await
            })
            .unwrap()
            .unwrap();
        let ready = worker.readiness();
        let directory_path = directory.path();
        let mut readiness = ready.0.clone();
        let scheduler = Scheduler::start_with_readiness(
            gpu,
            Limits::default(),
            Some(ready.clone()),
            move |audio| worker.recognize(audio),
        );
        let mut admission = scheduler.admit(Work::Live).unwrap();
        let (first, ()) = timeout(Duration::from_secs(5), async {
            tokio::join!(
                admission.decode_live_final(
                    vec![0.1],
                    #[cfg(feature = "turn-replay")]
                    None
                ),
                async {
                    readiness.wait_for(|ready| !*ready).await.unwrap();
                    assert!(scheduler.load().available);
                    fs::write(directory_path.join("allow-recovery"), []).unwrap();
                }
            )
        })
        .await
        .unwrap();
        assert_eq!(first.unwrap().text, "recovered");
        assert_eq!(admission.decode(vec![0.2]).await.unwrap().text, "recovered");
        assert!(ready.is_ready());
    }
}
