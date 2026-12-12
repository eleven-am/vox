use std::{
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tokio::{sync::Mutex, task::JoinHandle, time::timeout};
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
    ready: Arc<AtomicBool>,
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
            ready: Arc::new(AtomicBool::new(true)),
        })
    }

    pub fn readiness(&self) -> DecoderReadiness {
        DecoderReadiness(Arc::clone(&self.ready))
    }

    pub fn recognize(
        &self,
        audio: Vec<f32>,
    ) -> impl std::future::Future<Output = Result<Recognition>> + Send + 'static {
        let connection = Arc::clone(&self.connection);
        let ready = Arc::clone(&self.ready);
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
pub(crate) struct DecoderReadiness(Arc<AtomicBool>);

impl DecoderReadiness {
    pub fn is_ready(&self) -> bool {
        self.0.load(Ordering::Acquire)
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
        ready: &Arc<AtomicBool>,
    ) -> Result<Recognition> {
        if self
            .restart
            .as_ref()
            .is_some_and(|restart| restart.is_finished())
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
                ready.store(true, Ordering::Release);
                return Ok(result);
            }
            Ok(Ok(_)) => io::Error::other("CUDA worker sent an invalid transcript reply"),
            Ok(Err(error)) => error,
            Err(_) => io::Error::new(io::ErrorKind::TimedOut, "CUDA decode exceeded its deadline"),
        };
        ready.store(false, Ordering::Release);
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
            let ready = Arc::clone(ready);
            self.restart = Some(tokio::spawn(async move {
                let worker = start_worker(&config).await?;
                ready.store(true, Ordering::Release);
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
        let scheduler =
            Scheduler::start_on(gpu, Limits::default(), move |audio| worker.recognize(audio));
        let first = scheduler.admit(Work::Live).unwrap().decode(vec![0.1]).await;
        assert!(matches!(first, Err(Error::WorkerInterrupted(_))));
        assert!(scheduler.load().available);
        assert!(!ready.is_ready());
        fs::write(directory.path().join("allow-recovery"), []).unwrap();
        let result = timeout(Duration::from_secs(5), async {
            loop {
                match scheduler
                    .admit(Work::Recording)
                    .unwrap()
                    .decode(vec![0.1])
                    .await
                {
                    Err(Error::WorkerInterrupted(_)) => {
                        tokio::time::sleep(Duration::from_millis(10)).await
                    }
                    result => break result.unwrap(),
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(result.text, "recovered");
        assert!(ready.is_ready());
    }
}
