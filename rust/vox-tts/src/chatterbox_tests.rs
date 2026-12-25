use std::{fs, os::unix::fs::PermissionsExt};

use tokio::time::timeout;

use super::*;
use crate::{Request, Voice};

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
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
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
        .synthesize_text(request.clone(), "First request.".into())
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
        .synthesize_text(request.clone(), "Second request.".into())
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
    let mut after_idle = tts.synthesize_text(request, "After idle.".into()).unwrap();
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
