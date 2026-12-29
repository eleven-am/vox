//! Exercises interrupted Kokoro pieces through the actual synthesis service.

use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    os::unix::fs::PermissionsExt,
    process::Command,
    sync::Arc,
    time::{Duration, Instant},
};

use tokio::time::{interval, timeout};
use vox_runtime::{Class, Engine, Gpu};
use vox_tts::{Error, Event, Kokoro, KokoroConfig, Synthesis, Tts, Usage};

use super::reply_request;

const ARTICLE: &str = "The gate opened. The river rose. The bell rang.";
const PROBE: &str = "Hello.";
const FIRST: [f32; 2] = [0.25; 2];
const SECOND: [f32; 2] = [0.5; 2];
const THIRD: [f32; 2] = [0.75; 2];
const EVENT_LIMIT: Duration = Duration::from_secs(3);
const RECOVERY_WAIT: Duration = Duration::from_secs(8);

const WORKER: &str = r#"#!/bin/sh
set -eu
ready() {
    printf 'vox: cuda startup complete\n' >&2
    printf '{"status":"ready"}\n'
}
request() {
    IFS= read -r payload || exit 0
    printf '%s\n' "$payload" >> "$1/requests"
}
partial_pcm() {
    printf '{"status":"output","output":4096}\n'
    sample=0
    while [ "$sample" -lt 2048 ]; do
        printf '\000\000\200\077'
        sample=$((sample + 1))
    done
    exit 23
}
if [ ! -f "$1/initial" ]; then
    touch "$1/initial"
    ready
    request "$1"
    printf '{"status":"output","output":2}\n'
    printf '\000\000\200\076\000\000\200\076'
    request "$1"
    partial_pcm
fi
printf 'waiting\n' >> "$1/restarts"
IFS= read -r first_response < "$1/restart-gate"
ready
request "$1"
if [ "$first_response" = interrupt ]; then
    partial_pcm
fi
printf '{"status":"output","output":2}\n'
printf '\000\000\000\077\000\000\000\077'
request "$1"
printf '{"status":"output","output":2}\n'
printf '\000\000\100\077\000\000\100\077'
IFS= read -r unused || exit 0
exit 24
"#;

#[tokio::test]
async fn article_replays_only_the_interrupted_piece_without_publishing_partial_pcm() {
    let mut worker = FakeWorker::start();
    let mut article = worker.article();
    assert_audio(&mut article, FIRST).await;
    worker.wait_for_restart().await;

    let recognized = timeout(
        EVENT_LIMIT,
        worker
            .gpu
            .run(Engine::Recognition, Class::LiveFinal, 1, async {
                "recognized"
            }),
    )
    .await
    .expect("recognition waited on the Kokoro restart gate")
    .unwrap();
    assert_eq!(recognized, "recognized");
    assert_eq!(worker.requests().len(), 2);

    worker.release_restart("complete");
    assert_audio(&mut article, SECOND).await;
    assert_audio(&mut article, THIRD).await;
    assert_completed(&mut article, 6).await;

    let requests = worker.requests();
    assert_eq!(requests.len(), 4, "{requests:?}");
    assert_eq!(requests[1], requests[2], "retry changed the worker payload");
    assert_ne!(requests[0], requests[1]);
    assert_ne!(requests[1], requests[3]);
    assert_ne!(requests[0], requests[3]);
    worker.assert_one_restart();
}

#[tokio::test]
async fn article_fails_when_the_replacement_dies_in_the_same_piece() {
    let mut worker = FakeWorker::start();
    let mut article = worker.article();
    assert_audio(&mut article, FIRST).await;
    worker.wait_for_restart().await;
    worker.release_restart("interrupt");

    let failure = timeout(EVENT_LIMIT, article.next_event()).await.unwrap();
    assert!(matches!(failure, Err(Error::Model(_))), "{failure:?}");
    let requests = worker.requests();
    assert_eq!(requests.len(), 3, "{requests:?}");
    assert_eq!(requests[1], requests[2]);
    worker.assert_one_restart();
}

#[tokio::test]
async fn article_fails_when_the_restart_exceeds_the_eight_second_wait() {
    let worker = FakeWorker::start();
    let mut article = worker.article();
    assert_audio(&mut article, FIRST).await;
    worker.wait_for_restart().await;

    let waiting_since = Instant::now();
    let failure = timeout(RECOVERY_WAIT + Duration::from_secs(2), article.next_event())
        .await
        .expect("article waited too long for the replacement worker");
    let waited = waiting_since.elapsed();
    assert!(
        matches!(failure, Err(Error::WorkerInterrupted(_))),
        "{failure:?}"
    );
    assert!(
        waited >= RECOVERY_WAIT - Duration::from_secs(1),
        "article stopped waiting after {waited:?}"
    );
    assert_eq!(worker.requests().len(), 2);
    worker.assert_one_restart();
}

#[tokio::test]
async fn dropping_an_article_during_recovery_never_replays_its_piece() {
    let mut worker = FakeWorker::start();
    let mut article = worker.article();
    assert_audio(&mut article, FIRST).await;
    worker.wait_for_restart().await;
    assert_eq!(worker.tts.load().articles, 1);
    drop(article);
    wait_until(|| worker.tts.load().articles == 0).await;

    worker.release_restart("complete");
    wait_until(|| worker.tts.is_ready()).await;
    let mut probe = worker
        .tts
        .synthesize_text(reply_request(), PROBE.into())
        .unwrap();
    assert!(matches!(
        next(&mut probe).await,
        Some(Event::SpanStarted { .. })
    ));
    assert!(matches!(
        next(&mut probe).await,
        Some(Event::SpanSized { .. })
    ));
    assert_audio(&mut probe, SECOND).await;
    assert_completed(&mut probe, 2).await;

    let requests = worker.requests();
    assert_eq!(requests.len(), 3, "{requests:?}");
    assert_ne!(
        requests[1], requests[2],
        "dropped article replayed its piece"
    );
    worker.assert_one_restart();
}

#[tokio::test]
async fn shared_text_narration_reports_the_interruption_even_for_article_usage() {
    let worker = FakeWorker::start();
    let mut narration = worker
        .tts
        .synthesize_shared_text(Arc::new(article_request()), ARTICLE.into())
        .unwrap();
    assert_audio(&mut narration, FIRST).await;
    let failure = timeout(EVENT_LIMIT, narration.next_event()).await.unwrap();
    assert!(
        matches!(failure, Err(Error::WorkerInterrupted(_))),
        "{failure:?}"
    );
    worker.wait_for_restart().await;
    assert_eq!(worker.requests().len(), 2);
}

fn article_request() -> vox_tts::Request {
    vox_tts::Request {
        usage: Usage::Article,
        ..reply_request()
    }
}

async fn assert_audio(synthesis: &mut Synthesis, expected: [f32; 2]) {
    let event = next(synthesis).await;
    let Some(Event::Audio(audio)) = event else {
        panic!("expected PCM {expected:?}, received {event:?}");
    };
    assert_eq!(audio.sample_rate, 24_000);
    assert_eq!(audio.samples, expected);
}

async fn assert_completed(synthesis: &mut Synthesis, expected: u64) {
    let event = next(synthesis).await;
    assert!(
        matches!(event, Some(Event::Completed { samples }) if samples == expected),
        "expected completion with {expected} samples, received {event:?}"
    );
    assert!(next(synthesis).await.is_none());
}

async fn next(synthesis: &mut Synthesis) -> Option<Event> {
    timeout(EVENT_LIMIT, synthesis.next_event())
        .await
        .expect("synthesis did not produce its next event")
        .expect("synthesis failed")
}

async fn wait_until(mut reached: impl FnMut() -> bool) {
    let mut checks = interval(Duration::from_millis(5));
    timeout(EVENT_LIMIT, async {
        while !reached() {
            checks.tick().await;
        }
    })
    .await
    .expect("fixture did not reach the expected state");
}

struct FakeWorker {
    tts: Tts<Kokoro>,
    gpu: Gpu,
    restart_gate: File,
    directory: tempfile::TempDir,
}

impl FakeWorker {
    fn start() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let executable = directory.path().join("worker");
        fs::write(&executable, WORKER).unwrap();
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
        let gate_path = directory.path().join("restart-gate");
        assert!(Command::new("mkfifo")
            .arg(&gate_path)
            .status()
            .unwrap()
            .success());
        let restart_gate = OpenOptions::new()
            .read(true)
            .write(true)
            .open(gate_path)
            .unwrap();
        let gpu = Gpu::start().unwrap();
        let tts = Tts::start_on(
            gpu.clone(),
            KokoroConfig {
                cuda_worker: executable,
                model_directory: directory.path().to_path_buf(),
                cuda_device: 0,
            },
        )
        .unwrap();
        Self {
            tts,
            gpu,
            restart_gate,
            directory,
        }
    }

    fn article(&self) -> Synthesis {
        self.tts
            .synthesize_text(article_request(), ARTICLE.into())
            .unwrap()
    }

    async fn wait_for_restart(&self) {
        wait_until(|| self.directory.path().join("restarts").exists()).await;
        assert!(!self.tts.is_ready());
    }

    fn release_restart(&mut self, response: &str) {
        writeln!(self.restart_gate, "{response}").unwrap();
    }

    fn requests(&self) -> Vec<String> {
        fs::read_to_string(self.directory.path().join("requests"))
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    fn assert_one_restart(&self) {
        let restarts = fs::read_to_string(self.directory.path().join("restarts")).unwrap();
        assert_eq!(restarts, "waiting\n");
    }
}
