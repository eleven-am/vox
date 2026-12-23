use std::{io, sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use tokio::{
    sync::{watch, Mutex},
    task::JoinHandle,
    time::timeout,
};
use vox_runtime::cuda::{
    recovery::{Failure, RestartBudget},
    Worker, WorkerPresence,
};

use crate::{Config, Error, Result};

const DECODE_DEADLINE: Duration = Duration::from_secs(20);

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Recognition {
    pub text: String,
    pub tokens: Vec<String>,
    pub offsets: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub durations: Vec<u32>,
}

impl Recognition {
    fn validate_token_durations(&mut self, samples: usize) {
        if self.durations.len() != self.offsets.len()
            || self
                .offsets
                .iter()
                .zip(&self.durations)
                .any(|(start, duration)| u64::from(*start) + u64::from(*duration) > samples as u64)
        {
            self.durations.clear();
        }
    }
}

pub(crate) struct CudaWorker {
    connection: Arc<Mutex<Connection>>,
    ready: watch::Sender<bool>,
    presence: WorkerPresence,
}

struct Connection {
    config: Config,
    worker: Option<Worker>,
    restart: Option<JoinHandle<Result<Worker>>>,
    recovery: RestartBudget,
    presence: WorkerPresence,
}

impl CudaWorker {
    pub async fn start(config: &Config) -> Result<Self> {
        let presence = WorkerPresence::default();
        let worker = start_worker(config, &presence).await?;
        Ok(Self {
            connection: Arc::new(Mutex::new(Connection {
                config: config.clone(),
                worker: Some(worker),
                restart: None,
                recovery: RestartBudget::default(),
                presence: presence.clone(),
            })),
            ready: watch::channel(true).0,
            presence,
        })
    }

    pub fn readiness(&self) -> DecoderReadiness {
        DecoderReadiness(self.ready.subscribe())
    }

    pub fn presence(&self) -> WorkerPresence {
        self.presence.clone()
    }

    pub fn recognize(
        &self,
        audio: Arc<Vec<f32>>,
    ) -> impl std::future::Future<Output = Result<Recognition>> + Send + 'static {
        let connection = Arc::clone(&self.connection);
        let ready = self.ready.clone();
        async move {
            let samples = audio.len();
            let mut payload = Vec::with_capacity(4 + samples * 4);
            payload.extend((samples as u32).to_le_bytes());
            payload.extend(audio.iter().copied().flat_map(f32::to_le_bytes));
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

async fn start_worker(config: &Config, presence: &WorkerPresence) -> Result<Worker> {
    Worker::start_tracked(
        &config.cuda_worker,
        vec![
            config.parakeet_directory.clone().into_os_string(),
            config.cuda_warmup_wav.clone().into_os_string(),
            config.cuda_device.to_string().into(),
        ],
        presence,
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
                self.recovery.succeeded();
                ready.send_replace(true);
                return Ok(result);
            }
            Ok(Ok(_)) => Failure::Broken(io::Error::other(
                "CUDA worker sent an invalid transcript reply",
            )),
            Ok(Err(error)) => Failure::classify(error),
            Err(_) => Failure::Interrupted(io::Error::new(
                io::ErrorKind::TimedOut,
                "CUDA decode exceeded its deadline",
            )),
        };
        let (failure, interrupted) = match failure {
            Failure::Rejected(_) => {
                return Err(Error::InvalidAudio("Parakeet could not decode this audio"))
            }
            Failure::Interrupted(error) => (error, true),
            Failure::Broken(error) => (error, false),
        };
        ready.send_replace(false);
        let reaped = worker.stop_and_reap().await;
        self.worker.take();
        if interrupted && reaped && self.recovery.take() {
            let config = self.config.clone();
            let ready = ready.clone();
            let presence = self.presence.clone();
            self.restart = Some(tokio::spawn(async move {
                let worker = start_worker(&config, &presence).await?;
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
    use std::fs;

    use super::*;
    use crate::{
        scheduler::{Scheduler, Work},
        Limits,
    };

    #[test]
    fn invalid_optional_token_duration_preserves_the_transcript() {
        let mut result = Recognition {
            text: "hello".into(),
            tokens: vec!["hello".into()],
            offsets: vec![320],
            durations: vec![640],
        };
        result.validate_token_durations(800);
        assert!(result.durations.is_empty());
        assert!(valid_result(&result, 800));
        assert_eq!(result.text, "hello");
    }

    #[tokio::test]
    async fn successful_decode_rearms_restart_without_allowing_a_crash_loop() {
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("decoder");
        fs::write(
            &script,
            r#"
set -eu
starts=0
if [ -f "$1/starts" ]; then
    read -r starts < "$1/starts"
fi
starts=$((starts + 1))
printf '%s\n' "$starts" > "$1/starts"
if [ "$starts" = 2 ]; then
    while [ ! -e "$1/allow-recovery" ]; do
        sleep 0.02
    done
fi
printf '%s\n' 'vox: cuda startup complete' >&2
printf '%s\n' '{"status":"ready"}'
dd bs=1 count=8 of="$1/request" 2>/dev/null
case "$starts" in
    1)
        mv "$1/request" "$1/interrupted-live"
        ;;
    2)
        cmp "$1/request" "$1/interrupted-live"
        printf '{"status":"output","output":{"text":"worker %s","tokens":[],"offsets":[]}}\n' "$starts"
        dd bs=1 count=8 of="$1/interrupted-recording" 2>/dev/null
        ;;
    3)
        cmp "$1/request" "$1/interrupted-recording"
        for request in 1 2; do
            printf '{"status":"output","output":{"text":"worker %s request %s","tokens":[],"offsets":[]}}\n' "$starts" "$request"
            dd bs=1 count=8 of=/dev/null 2>/dev/null
        done
        ;;
esac
exit 1
"#,
        )
        .unwrap();
        let config = Config {
            cuda_worker: "/bin/sh".into(),
            cuda_device: 0,
            parakeet_directory: script,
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
        assert_eq!(first.unwrap().text, "worker 2");
        assert!(ready.is_ready());
        let mut recording = scheduler.admit(Work::Recording).unwrap();
        let recovered = timeout(
            Duration::from_secs(5),
            recording.decode_recording(vec![0.2]),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(recovered.text, "worker 3 request 1");
        drop(recording);
        let second = timeout(
            Duration::from_secs(5),
            admission.decode_live_final(
                vec![0.3],
                #[cfg(feature = "turn-replay")]
                None,
            ),
        )
        .await
        .unwrap();
        assert_eq!(second.unwrap().text, "worker 3 request 2");
        let third = timeout(
            Duration::from_secs(5),
            admission.decode_live_final(
                vec![0.4],
                #[cfg(feature = "turn-replay")]
                None,
            ),
        )
        .await
        .unwrap();
        assert!(matches!(third, Err(Error::Model(_))));
        assert!(!ready.is_ready());
        assert_eq!(
            fs::read_to_string(directory_path.join("starts")).unwrap(),
            "4\n"
        );
    }

    #[tokio::test]
    async fn a_rejected_window_fails_one_decode_and_keeps_the_worker() {
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("decoder");
        fs::write(
            &script,
            r#"
set -eu
printf 'start\n' >> "$1/starts"
printf '%s\n' 'vox: cuda startup complete' >&2
printf '%s\n' '{"status":"ready"}'
while dd bs=1 count=8 of="$1/request" 2>/dev/null && [ -s "$1/request" ]; do
    printf '%s\n' '{"status":"rejected","reason":"out-of-range timestamp"}'
done
"#,
        )
        .unwrap();
        let config = Config {
            cuda_worker: "/bin/sh".into(),
            cuda_device: 0,
            parakeet_directory: script,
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
        let scheduler = Scheduler::start_with_readiness(
            gpu,
            Limits::default(),
            Some(ready.clone()),
            move |audio| worker.recognize(audio),
        );

        for _ in 0..2 {
            let mut recording = scheduler.admit(Work::Recording).unwrap();
            let result = timeout(
                Duration::from_secs(5),
                recording.decode_recording(vec![0.2]),
            )
            .await
            .unwrap();
            assert!(matches!(result, Err(Error::InvalidAudio(_))), "{result:?}");
            assert!(ready.is_ready());
            assert!(scheduler.load().available);
        }
        assert_eq!(
            fs::read_to_string(directory.path().join("starts")).unwrap(),
            "start\n"
        );
    }
}
