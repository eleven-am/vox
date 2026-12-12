#![cfg(target_os = "linux")]

use std::{fs, os::unix::fs::PermissionsExt, path::Path, time::Duration};

use tokio::time::{sleep, timeout};
use vox_runtime::{Class, Engine, Gpu};
use vox_tts::{Error, Event, Kokoro, KokoroConfig, Request, Tts, Usage, Voice};

#[tokio::test]
async fn worker_exit_fails_the_reply_without_blocking_recognition_during_recovery() {
    let directory = tempfile::tempdir().unwrap();
    let executable = directory.path().join("worker");
    fs::write(
        &executable,
        r#"#!/bin/sh
if [ -f "$1/started" ]; then
    printf 'restart\n' >> "$1/starts"
    while [ ! -f "$1/allow-restart" ]; do sleep 0.02; done
else
    touch "$1/started"
    printf 'initial\n' >> "$1/starts"
fi
printf 'vox: cuda startup complete\n' >&2
printf '{"status":"ready"}\n'
IFS= read -r request
exit 23
"#,
    )
    .unwrap();
    fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
    let config = KokoroConfig {
        cuda_worker: executable,
        model_directory: directory.path().to_path_buf(),
        cuda_device: 0,
    };
    let gpu = Gpu::start().unwrap();
    let tts = Tts::start_on(gpu.clone(), config).unwrap();
    assert!(tts.is_ready());
    let request = Request {
        usage: Usage::Reply,
        voice: Voice::Default,
        speed: 1.0,
        language: None,
    };

    assert!(matches!(
        failed_reply(&tts, request.clone()).await,
        Error::WorkerInterrupted(_)
    ));
    assert!(!tts.is_ready());
    assert!(matches!(
        failed_reply(&tts, request.clone()).await,
        Error::WorkerInterrupted(_)
    ));
    wait_for_starts(directory.path(), "initial\nrestart\n").await;
    timeout(
        Duration::from_secs(2),
        gpu.run(Engine::Recognition, Class::LiveFinal, 1, async { 23 }),
    )
    .await
    .expect("recognition must not wait for the recovery gate")
    .unwrap();
    fs::write(directory.path().join("allow-restart"), []).unwrap();

    let terminal = timeout(Duration::from_secs(5), async {
        loop {
            match failed_reply(&tts, request.clone()).await {
                Error::WorkerInterrupted(_) => sleep(Duration::from_millis(20)).await,
                error => break error,
            }
        }
    })
    .await
    .unwrap();
    assert!(matches!(terminal, Error::Model(_)));
    assert_eq!(
        fs::read_to_string(directory.path().join("starts")).unwrap(),
        "initial\nrestart\n"
    );
    timeout(Duration::from_secs(2), async {
        while tts.load().gpu.available {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("terminal failure did not close synthesis");
}

async fn failed_reply(tts: &Tts<Kokoro>, request: Request) -> Error {
    let mut reply = tts.from_text(request, "Hello.".into()).unwrap();
    timeout(Duration::from_secs(5), async {
        loop {
            match reply.next_event().await {
                Ok(Some(Event::SpanStarted { .. })) => (),
                Err(error) => return error,
                other => panic!("worker exit produced unexpected synthesis output: {other:?}"),
            }
        }
    })
    .await
    .unwrap()
}

async fn wait_for_starts(directory: &Path, expected: &str) {
    timeout(Duration::from_secs(2), async {
        while fs::read_to_string(directory.join("starts")).ok().as_deref() != Some(expected) {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
}
