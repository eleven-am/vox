use std::{io, path::PathBuf, sync::Arc, time::Duration};

use tokio::{
    sync::{watch, Mutex},
    task::JoinHandle,
    time::{sleep_until, timeout, Instant},
};
use vox_runtime::cuda::{
    headroom::{available_ram_mib, available_vram_mib},
    recovery::{Failure, RestartBudget},
    reference::{encode_reference_request, validate_reference, GenerationParams},
    ResidentWorker, Worker, WorkerPresence, MAX_SYNTHESIS_SECONDS,
};

use crate::{
    text::valid_chunk,
    worker_support::{model_error, valid_pcm},
    Capabilities, Error, Pcm, ReferenceVoice, Request, Result, Synthesizer, Voice,
};

pub const CHATTERBOX_MODEL: &str = "chatterbox-tts-turbo:0.1.7";
const SAMPLE_RATE: u32 = 24_000;
const MAX_SAMPLES: usize = (MAX_SYNTHESIS_SECONDS * SAMPLE_RATE) as usize;
const SYNTHESIS_DEADLINE: Duration = Duration::from_secs(30);
const LOAD_RETRY_DELAY: Duration = Duration::from_secs(10);

#[derive(Clone)]
pub struct ChatterboxConfig {
    pub cuda_worker: PathBuf,
    pub model_directory: PathBuf,
    pub cuda_device: u32,
    pub minimum_free_vram_mib: u64,
    pub minimum_free_ram_mib: u64,
    /// How long an idle worker stays loaded; `None` keeps it loaded.
    pub idle_timeout: Option<Duration>,
}

pub struct Chatterbox {
    worker: Arc<Mutex<ChatterboxWorker>>,
    activity: watch::Sender<Option<Instant>>,
    reaper: JoinHandle<()>,
    presence: WorkerPresence,
}

struct ChatterboxWorker {
    config: ChatterboxConfig,
    process: Option<Worker>,
    phrase_leases: Arc<()>,
    retry_at: Option<Instant>,
    recovery: RestartBudget,
    unreaped: bool,
    presence: WorkerPresence,
    #[cfg(test)]
    fake_headroom: bool,
}

pub struct ChatterboxPhrase {
    text: String,
    speed: f32,
    generation: GenerationParams,
    reference: ReferenceVoice,
    worker_lease: Arc<()>,
}

impl Chatterbox {
    /// Creates the Chatterbox adapter without loading its worker.
    ///
    /// The worker loads on first use and unloads after `idle_timeout`. With no
    /// idle timeout the worker is kept warm: loading starts in the background at
    /// once and the worker is never unloaded for idleness. A failed background
    /// load is logged and retried by the next request, which reports the
    /// failure. Fails if a path is empty, a memory limit is zero or the idle
    /// limit is under one second.
    pub fn new(config: ChatterboxConfig) -> Result<Self> {
        if config.cuda_worker.as_os_str().is_empty()
            || config.model_directory.as_os_str().is_empty()
        {
            return Err(Error::Invalid(
                "Chatterbox worker and model paths are required",
            ));
        }
        if config.minimum_free_vram_mib == 0
            || config.minimum_free_ram_mib == 0
            || config
                .idle_timeout
                .is_some_and(|idle| idle < Duration::from_secs(1))
        {
            return Err(Error::Invalid(
                "Chatterbox needs positive memory limits and an idle limit of at least one second",
            ));
        }
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|_| Error::Invalid("Chatterbox requires a Tokio runtime"))?;
        let presence = WorkerPresence::default();
        let keep_warm = config.idle_timeout.is_none();
        let worker = Arc::new(Mutex::new(ChatterboxWorker {
            config,
            process: None,
            phrase_leases: Arc::new(()),
            retry_at: None,
            recovery: RestartBudget::default(),
            unreaped: false,
            presence: presence.clone(),
            #[cfg(test)]
            fake_headroom: false,
        }));
        let (activity, idle) = watch::channel(None);
        let reaper = runtime.spawn(reap_idle(Arc::downgrade(&worker), idle));
        let chatterbox = Self {
            worker,
            activity,
            reaper,
            presence,
        };
        if keep_warm {
            chatterbox.warm();
        }
        Ok(chatterbox)
    }

    /// Starts loading the worker in the background, as a first request would.
    ///
    /// A loaded worker then follows the usual idle policy. A failed load is
    /// logged as a warning and retried by the next request, which reports the
    /// failure.
    pub fn warm(&self) {
        let worker = Arc::clone(&self.worker);
        let activity = self.activity.clone();
        tokio::spawn(async move {
            let mut worker = worker.lock().await;
            match worker.ensure_started().await {
                Ok(()) => {
                    activity.send_replace(worker.config.idle_deadline());
                }
                Err(error) => tracing::warn!("Failed to preload {CHATTERBOX_MODEL}: {error}"),
            }
        });
    }
}

impl crate::Tts<Chatterbox> {
    /// Starts loading the Chatterbox worker in the background.
    pub fn warm(&self) {
        if let Some(adapter) = self.adapter() {
            adapter.warm();
        }
    }

    pub fn resident_worker(&self, include_rss: bool) -> Option<ResidentWorker> {
        self.adapter()?.presence.snapshot(include_rss)
    }

    pub async fn evict_idle(&self) -> Result<bool> {
        let Some(idle) = self.reserve_idle() else {
            return Ok(false);
        };
        let Some(adapter) = self.adapter() else {
            return Ok(false);
        };
        tokio::spawn(async move {
            let _idle = idle;
            let mut worker = adapter.worker.lock().await;
            if Arc::strong_count(&worker.phrase_leases) > 1 {
                return Ok(false);
            }
            let evicted = worker.stop_process().await?;
            if evicted {
                adapter.activity.send_replace(None);
            }
            Ok(evicted)
        })
        .await
        .map_err(|error| Error::WorkerUnavailable(error.to_string()))?
    }
}

impl ChatterboxConfig {
    pub fn new(cuda_worker: PathBuf, model_directory: PathBuf, cuda_device: u32) -> Self {
        Self {
            cuda_worker,
            model_directory,
            cuda_device,
            minimum_free_vram_mib: 6 * 1024,
            minimum_free_ram_mib: 3 * 1024,
            idle_timeout: Some(Duration::from_secs(300)),
        }
    }

    /// When a worker last used now becomes idle enough to unload, if ever.
    /// An idle limit too long for the clock to represent never unloads it.
    fn idle_deadline(&self) -> Option<Instant> {
        self.idle_timeout
            .and_then(|idle| Instant::now().checked_add(idle))
    }
}

impl Drop for Chatterbox {
    fn drop(&mut self) {
        self.reaper.abort();
    }
}

async fn reap_idle(
    worker: std::sync::Weak<Mutex<ChatterboxWorker>>,
    mut activity: watch::Receiver<Option<Instant>>,
) {
    loop {
        let deadline = *activity.borrow_and_update();
        match deadline {
            None => {
                if activity.changed().await.is_err() {
                    return;
                }
            }
            Some(deadline) => tokio::select! {
                biased;
                changed = activity.changed() => if changed.is_err() { return },
                _ = sleep_until(deadline) => {
                    let Some(owner) = worker.upgrade() else { return };
                    let mut worker = owner.lock().await;
                    if *activity.borrow() != Some(deadline) {
                        continue;
                    }
                    if Arc::strong_count(&worker.phrase_leases) > 1 {
                        let Some(retry) = worker.config.idle_deadline() else { return };
                        drop(worker);
                        tokio::select! {
                            changed = activity.changed() => if changed.is_err() { return },
                            _ = sleep_until(retry) => (),
                        }
                        continue;
                    }
                    let _ = worker.stop_process().await;
                    drop(worker);
                    if activity.changed().await.is_err() {
                        return;
                    }
                }
            },
        }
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
        if !request.generation.is_valid() {
            return Err(Error::Invalid(
                "Chatterbox accepts max_new_tokens of 1–4096 and repetition_penalty of 0.01–10",
            ));
        }
        let reference = reference_voice(request)?;
        validate_reference(reference.sample_rate, &reference.samples).map_err(|_| {
            Error::Invalid(
                "Chatterbox Turbo requires 1–10 seconds of audible reference audio at 8–48 kHz",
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
        let mut worker = self.worker.lock().await;
        worker.ensure_started().await?;
        self.activity.send_replace(worker.config.idle_deadline());
        Ok(vec![ChatterboxPhrase {
            text,
            speed: request.speed,
            generation: request.generation,
            reference: reference.clone(),
            worker_lease: Arc::clone(&worker.phrase_leases),
        }])
    }

    async fn synthesize(&self, phrase: Self::Prepared) -> Result<Pcm> {
        let _lease = phrase.worker_lease;
        let payload = encode_reference_request(
            phrase.text,
            phrase.speed,
            phrase.reference.sample_rate,
            &phrase.reference.samples,
            phrase.generation,
        )
        .map_err(model_error)?;
        let mut worker = self.worker.try_lock().map_err(|_| Error::Busy)?;
        let result = worker.synthesize(&payload).await;
        self.activity.send_replace(worker.config.idle_deadline());
        result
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
    async fn stop_process(&mut self) -> Result<bool> {
        let Some(process) = self.process.as_mut() else {
            return Ok(false);
        };
        if !process.stop_and_reap().await {
            self.unreaped = true;
            return Err(Error::WorkerUnavailable(
                "Chatterbox worker termination was not confirmed".into(),
            ));
        }
        self.process.take();
        self.unreaped = false;
        Ok(true)
    }

    async fn ensure_started(&mut self) -> Result<()> {
        if self.unreaped {
            return Err(Error::WorkerUnavailable(
                "Chatterbox worker termination was not confirmed".into(),
            ));
        }
        if self.process.is_some() {
            return Ok(());
        }
        if self.retry_at.is_some_and(|retry| Instant::now() < retry) {
            return Err(Error::Busy);
        }
        let result = self.start_with_headroom().await;
        match result {
            Ok(worker) => {
                self.process = Some(worker);
                self.retry_at = None;
                Ok(())
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                self.retry_at = Some(Instant::now() + LOAD_RETRY_DELAY);
                Err(Error::Busy)
            }
            Err(error) => {
                self.retry_at = Some(Instant::now() + LOAD_RETRY_DELAY);
                Err(Error::WorkerInterrupted(format!(
                    "Chatterbox startup: {error}"
                )))
            }
        }
    }

    async fn start_with_headroom(&self) -> io::Result<Worker> {
        let config = &self.config;
        #[cfg(test)]
        let fake_headroom = self.fake_headroom;
        #[cfg(not(test))]
        let fake_headroom = false;
        if !fake_headroom {
            let vram = available_vram_mib(config.cuda_device).await?;
            let ram = available_ram_mib()?;
            config.require_headroom(vram, ram)?;
        }
        Worker::start_tracked(
            &config.cuda_worker,
            vec![
                config.model_directory.clone().into_os_string(),
                config.cuda_device.to_string().into(),
            ],
            &self.presence,
        )
        .await
    }

    async fn synthesize(&mut self, payload: &[u8]) -> Result<Pcm> {
        if self.unreaped {
            return Err(Error::Model(
                "Chatterbox worker termination was not confirmed".into(),
            ));
        }
        let Some(process) = self.process.as_mut() else {
            return Err(Error::WorkerInterrupted(
                "Chatterbox worker is unavailable for this phrase".into(),
            ));
        };
        let failure = match timeout(
            SYNTHESIS_DEADLINE,
            process.request_audio(payload, MAX_SAMPLES),
        )
        .await
        {
            Ok(Ok(mut samples)) if valid_pcm(&samples, MAX_SAMPLES) => {
                self.recovery.succeeded();
                for sample in &mut samples {
                    *sample = sample.clamp(-1.0, 1.0);
                }
                return Ok(Pcm {
                    samples,
                    sample_rate: SAMPLE_RATE,
                });
            }
            Ok(Ok(_)) => Failure::Broken(io::Error::other("Chatterbox returned invalid audio")),
            Ok(Err(error)) => Failure::classify(error),
            Err(_) => Failure::Interrupted(io::Error::new(
                io::ErrorKind::TimedOut,
                "Chatterbox exceeded the synthesis deadline",
            )),
        };
        let error = match &failure {
            Failure::Rejected(reason) => return Err(Error::Rejected(reason.clone())),
            Failure::Interrupted(error) | Failure::Broken(error) => error.to_string(),
        };
        let reaped = self.stop_process().await.is_ok_and(|stopped| stopped);
        if self.recovery.allows_restart(&failure, reaped) {
            Err(Error::WorkerInterrupted(error))
        } else if !reaped {
            Err(Error::Model(format!(
                "{error}; Chatterbox worker termination was not confirmed"
            )))
        } else {
            Err(Error::Model(error))
        }
    }
}

impl ChatterboxConfig {
    fn require_headroom(&self, vram_mib: u64, ram_mib: u64) -> io::Result<()> {
        if vram_mib >= self.minimum_free_vram_mib && ram_mib >= self.minimum_free_ram_mib {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "not enough measured memory to load Chatterbox",
            ))
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::{fs, os::unix::fs::PermissionsExt};

    use super::*;

    #[test]
    fn cold_start_requires_both_ram_and_vram_headroom() {
        let config = ChatterboxConfig::new("worker".into(), "models".into(), 0);
        let vram = config.minimum_free_vram_mib;
        let ram = config.minimum_free_ram_mib;
        assert!(config.require_headroom(vram, ram).is_ok());
        assert_eq!(
            config.require_headroom(vram - 1, ram).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        assert_eq!(
            config.require_headroom(vram, ram - 1).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
    }

    #[derive(Clone, Default)]
    struct Warnings(Arc<std::sync::Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Warnings {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if *event.metadata().level() == tracing::Level::WARN {
                let mut message = Message::default();
                event.record(&mut message);
                self.0.lock().unwrap().push(message.0);
            }
        }
    }

    #[derive(Default)]
    struct Message(String);

    impl tracing::field::Visit for Message {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
    }

    #[tokio::test]
    async fn a_failed_warm_load_is_logged_as_a_warning() {
        use tracing_subscriber::layer::SubscriberExt;

        let warnings = Warnings::default();
        let _logging =
            tracing::subscriber::set_default(tracing_subscriber::registry().with(warnings.clone()));
        let directory = tempfile::tempdir().unwrap();
        let config = ChatterboxConfig::new(
            directory.path().join("missing-worker"),
            directory.path().into(),
            0,
        );
        let chatterbox = Chatterbox::new(config).unwrap();
        chatterbox.worker.lock().await.fake_headroom = true;
        chatterbox.warm();
        timeout(Duration::from_secs(2), async {
            while warnings.0.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let logged = warnings.0.lock().unwrap();
        assert!(
            logged[0].starts_with(&format!("Failed to preload {CHATTERBOX_MODEL}: ")),
            "{logged:?}"
        );
    }

    #[tokio::test]
    async fn idle_limits_beyond_an_hour_are_accepted() {
        let mut config = ChatterboxConfig::new("worker".into(), "models".into(), 0);
        config.idle_timeout = Some(Duration::from_secs(7200));
        assert!(Chatterbox::new(config.clone()).is_ok());
        config.idle_timeout = Some(Duration::from_secs(u64::MAX));
        assert_eq!(config.idle_deadline(), None);
    }

    #[tokio::test]
    async fn cold_worker_leaves_gpu_lane_open_and_reloads_after_idle() {
        let directory = tempfile::tempdir().unwrap();
        let worker = directory.path().join("worker");
        fs::write(
            &worker,
            r#"#!/bin/sh
printf x >> "$1/starts"
while [ ! -e "$1/allow-startup" ]; do
    sleep 0.02
done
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
        let mut config = ChatterboxConfig::new(worker, directory.path().into(), 0);
        config.idle_timeout = Some(Duration::from_secs(3));
        let chatterbox = Chatterbox::new(config).unwrap();
        chatterbox.worker.lock().await.fake_headroom = true;
        let gpu = vox_runtime::Gpu::start().unwrap();
        let tts = crate::Tts::new(gpu.clone(), chatterbox).unwrap();
        let request = Request {
            usage: crate::Usage::Reply,
            voice: Voice::Reference(ReferenceVoice {
                samples: Arc::from(vec![0.1; 16_000]),
                sample_rate: 16_000,
            }),
            speed: 1.0,
            language: Some("en".into()),
            generation: Default::default(),
        };
        let first = tts
            .from_text(request.clone(), "First request.".into())
            .unwrap();
        timeout(Duration::from_secs(8), async {
            while !directory.path().join("starts").exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let recognition = timeout(
            Duration::from_secs(1),
            gpu.run(
                vox_runtime::Engine::Recognition,
                vox_runtime::Class::LiveFinal,
                1,
                async { "live work completed" },
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(recognition, "live work completed");
        fs::write(directory.path().join("allow-startup"), []).unwrap();
        timeout(Duration::from_secs(8), async {
            while !directory.path().join("request-1").exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert!(!tts.evict_idle().await.unwrap());
        drop(first);
        let mut second = tts
            .from_text(request.clone(), "Second request.".into())
            .unwrap();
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
        while second.next_event().await.unwrap().is_some() {}
        assert!(tts.resident_worker(false).is_some());
        assert!(tts.evict_idle().await.unwrap());
        assert!(tts.resident_worker(false).is_none());
        assert!(!tts.evict_idle().await.unwrap());
        let mut after_idle = tts.from_text(request, "After idle.".into()).unwrap();
        timeout(Duration::from_secs(8), async {
            while after_idle.next_event().await.unwrap().is_some() {}
        })
        .await
        .unwrap();
        assert_eq!(fs::read(directory.path().join("starts")).unwrap(), b"xx");
        assert!(tts.resident_worker(false).is_some());
        timeout(Duration::from_secs(6), async {
            while tts.resident_worker(false).is_some() {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap();
        tts.shutdown();
    }
}
