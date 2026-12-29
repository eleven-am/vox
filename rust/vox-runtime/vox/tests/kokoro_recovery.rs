#![cfg(target_os = "linux")]

#[path = "kokoro_recovery/article.rs"]
mod article;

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
        generation: Default::default(),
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

#[tokio::test]
async fn a_rejected_piece_fails_one_request_and_leaves_synthesis_open() {
    let directory = tempfile::tempdir().unwrap();
    let tts = start_fake_kokoro(
        directory.path(),
        r#"printf 'start\n' >> "$1/starts"
printf 'vox: cuda startup complete\n' >&2
printf '{"status":"ready"}\n'
while IFS= read -r request; do
    printf '{"status":"rejected","reason":"silent audio"}\n'
done
"#,
    );

    for _ in 0..2 {
        assert!(matches!(
            failed_reply(&tts, reply_request()).await,
            Error::Rejected(_)
        ));
        assert!(tts.is_ready());
    }
    assert_eq!(
        fs::read_to_string(directory.path().join("starts")).unwrap(),
        "start\n"
    );
}

#[tokio::test]
async fn an_engine_failure_restarts_the_worker_instead_of_closing_synthesis() {
    let directory = tempfile::tempdir().unwrap();
    let tts = start_fake_kokoro(
        directory.path(),
        r#"printf 'start\n' >> "$1/starts"
printf 'vox: cuda startup complete\n' >&2
printf '{"status":"ready"}\n'
IFS= read -r request
if [ "$(wc -l < "$1/starts")" -gt 1 ]; then
    printf '{"status":"output","output":2}\n'
    printf '\000\000\200\076\000\000\200\076'
    IFS= read -r request
fi
printf '{"status":"failed","reason":"Kokoro returned no audio"}\n'
exit 1
"#,
    );

    assert!(matches!(
        failed_reply(&tts, reply_request()).await,
        Error::WorkerInterrupted(_)
    ));
    synthesized_after_recovery(&tts).await;
    assert_eq!(
        fs::read_to_string(directory.path().join("starts")).unwrap(),
        "start\nstart\n"
    );
}

#[tokio::test]
async fn a_successful_reply_rearms_the_worker_restart() {
    let directory = tempfile::tempdir().unwrap();
    let tts = start_fake_kokoro(
        directory.path(),
        r#"printf 'start\n' >> "$1/starts"
printf 'vox: cuda startup complete\n' >&2
printf '{"status":"ready"}\n'
if [ "$(wc -l < "$1/starts")" -gt 1 ]; then
    IFS= read -r request
    printf '{"status":"output","output":2}\n'
    printf '\000\000\200\076\000\000\200\076'
fi
IFS= read -r request
exit 23
"#,
    );

    for _ in 0..2 {
        assert!(matches!(
            failed_reply(&tts, reply_request()).await,
            Error::WorkerInterrupted(_)
        ));
        synthesized_after_recovery(&tts).await;
    }
    assert_eq!(
        fs::read_to_string(directory.path().join("starts")).unwrap(),
        "start\nstart\nstart\n"
    );
}

fn start_fake_kokoro(directory: &Path, script: &str) -> Tts<Kokoro> {
    let executable = directory.join("worker");
    fs::write(&executable, format!("#!/bin/sh\n{script}")).unwrap();
    fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
    let config = KokoroConfig {
        cuda_worker: executable,
        model_directory: directory.to_path_buf(),
        cuda_device: 0,
    };
    Tts::start_on(Gpu::start().unwrap(), config).unwrap()
}

fn reply_request() -> Request {
    Request {
        usage: Usage::Reply,
        voice: Voice::Default,
        speed: 1.0,
        language: None,
        generation: Default::default(),
    }
}

async fn synthesized_after_recovery(tts: &Tts<Kokoro>) {
    timeout(Duration::from_secs(5), async {
        loop {
            let mut reply = tts
                .synthesize_text(reply_request(), "Hello.".into())
                .unwrap();
            loop {
                match reply.next_event().await {
                    Ok(Some(Event::Completed { .. })) | Ok(None) => return,
                    Ok(Some(_)) => (),
                    Err(Error::WorkerInterrupted(_)) => break,
                    Err(error) => panic!("recovered worker failed to synthesize: {error:?}"),
                }
            }
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("worker did not recover");
}

async fn failed_reply(tts: &Tts<Kokoro>, request: Request) -> Error {
    let mut reply = tts.synthesize_text(request, "Hello.".into()).unwrap();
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
