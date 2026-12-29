//! Exercises interrupted Kokoro pieces through the actual synthesis service.

#[path = "fixture.rs"]
mod fixture;

use std::{
    fs,
    sync::Arc,
    time::{Duration, Instant},
};

use fixture::FakeWorker;
use tokio::time::{interval, timeout};
use vox_tts::{Error, Event, Synthesis, Usage};

use super::reply_request;

const ARTICLE: &str = "The gate opened. The river rose. The bell rang.";
const PROBE: &str = "Hello.";
const FIRST: [f32; 2] = [0.25; 2];
const SECOND: [f32; 2] = [0.5; 2];
const THIRD: [f32; 2] = [0.75; 2];
const EVENT_LIMIT: Duration = Duration::from_secs(3);
const RECOVERY_WAIT: Duration = Duration::from_secs(8);

#[tokio::test]
async fn article_replays_only_the_interrupted_piece_without_publishing_partial_pcm() {
    let mut worker = FakeWorker::start();
    let mut article = worker.article();
    assert_audio(&mut article, FIRST).await;
    worker.wait_for_restart().await;

    assert_eq!(
        worker.requests().len(),
        2,
        "{ARTICLE}: requests before restart"
    );
    worker.release_restart("complete");
    assert_audio(&mut article, SECOND).await;
    assert_audio(&mut article, THIRD).await;
    assert_completed(&mut article, 6).await;

    let requests = worker.requests();
    assert_eq!(requests.len(), 4, "{ARTICLE}: worker requests {requests:?}");
    assert_eq!(requests[1], requests[2], "retry changed the worker payload");
    assert_ne!(requests[0], requests[1], "{ARTICLE}: first piece replayed");
    assert_ne!(
        requests[1], requests[3],
        "{ARTICLE}: second piece replayed twice"
    );
    assert_ne!(
        requests[0], requests[3],
        "{ARTICLE}: final piece must differ from first"
    );
    worker.assert_one_restart();
}

#[tokio::test]
async fn successful_recovery_logs_the_request_id_once() {
    use tracing::level_filters::LevelFilter;
    use vox::logging::{Format, Settings};

    let file = tempfile::NamedTempFile::new().expect("create recovery log");
    let settings = Settings {
        level: LevelFilter::INFO,
        format: Format::Plain,
    };
    let output = file.reopen().expect("open recovery log for writing");
    let _subscriber = tracing::subscriber::set_default(vox::logging::subscriber(settings, output));
    let mut worker = FakeWorker::start();
    let mut article = tracing::info_span!(target: "vox::test", "request", rid = "recover-article")
        .in_scope(|| worker.article());

    assert_audio(&mut article, FIRST).await;
    worker.wait_for_restart().await;
    worker.release_restart("complete");
    assert_audio(&mut article, SECOND).await;
    assert_audio(&mut article, THIRD).await;
    assert_completed(&mut article, 6).await;

    let output = fs::read_to_string(file.path()).expect("read recovery log");
    let lines = output
        .lines()
        .filter(|line| {
            line.contains("[rid=recover-article]")
                && line.contains("Recovered an interrupted article piece after worker restart")
        })
        .count();
    assert_eq!(
        lines, 1,
        "{ARTICLE}: expected one recovery with rid, got {output}"
    );
}

#[tokio::test]
async fn a_poison_piece_fails_its_article_and_leaves_the_next_request_usable() {
    let mut worker = FakeWorker::start();
    let mut article = worker.article();
    assert_audio(&mut article, FIRST).await;
    worker.wait_for_restart().await;
    worker.release_restart("interrupt");

    let failure = timeout(EVENT_LIMIT, article.next_event())
        .await
        .expect("interrupted article hung");
    assert!(
        matches!(failure, Err(Error::WorkerInterrupted(_))),
        "second interruption got {failure:?}, want WorkerInterrupted"
    );
    let requests = worker.requests();
    assert_eq!(requests.len(), 3, "poison piece requests: {requests:?}");
    assert_eq!(requests[1], requests[2], "retry changed the poison piece");
    worker.release_restart("complete");
    wait_until(|| worker.tts.is_ready()).await;
    let mut next_article = worker
        .tts
        .synthesize_article(article_request(), PROBE.into())
        .expect("post-interruption article admission");
    assert_audio(&mut next_article, SECOND).await;
    assert_completed(&mut next_article, 2).await;
    let requests = worker.requests();
    assert_eq!(
        requests.len(),
        4,
        "post-interruption requests: {requests:?}"
    );
    assert_ne!(requests[2], requests[3], "poison piece replayed twice");
}

#[tokio::test]
async fn restart_failure_ends_the_article_before_the_wait_deadline() {
    let mut worker = FakeWorker::start();
    let mut article = worker.article();
    assert_audio(&mut article, FIRST).await;
    worker.wait_for_restart().await;
    worker.release_restart("startup_failure");
    let failure = timeout(EVENT_LIMIT, article.next_event())
        .await
        .expect("failed restart left the article waiting");
    assert!(
        matches!(failure, Err(Error::WorkerInterrupted(_))),
        "failed restart got {failure:?}, want WorkerInterrupted"
    );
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
        "{ARTICLE}: got {failure:?}, want WorkerInterrupted"
    );
    assert!(
        waited >= RECOVERY_WAIT - Duration::from_secs(1),
        "article stopped waiting after {waited:?}"
    );
    assert_eq!(worker.requests().len(), 2, "{ARTICLE}: expected no replay");
    worker.assert_one_restart();
}

#[tokio::test]
async fn dropping_an_article_during_recovery_never_replays_its_piece() {
    let mut worker = FakeWorker::start();
    let mut article = worker.article();
    assert_audio(&mut article, FIRST).await;
    worker.wait_for_restart().await;
    assert_eq!(
        worker.tts.load().articles,
        1,
        "{ARTICLE}: expected one admitted article"
    );
    drop(article);
    wait_until(|| worker.tts.load().articles == 0).await;

    worker.release_restart("complete");
    wait_until(|| worker.tts.is_ready()).await;
    let mut probe = worker
        .tts
        .synthesize_text(reply_request(), PROBE.into())
        .expect("admit probe reply");
    let start = next(&mut probe).await;
    assert!(
        matches!(start, Some(Event::SpanStarted { .. })),
        "{PROBE}: got {start:?}, want SpanStarted"
    );
    let size = next(&mut probe).await;
    assert!(
        matches!(size, Some(Event::SpanSized { .. })),
        "{PROBE}: got {size:?}, want SpanSized"
    );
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
async fn narration_reports_the_interruption_even_for_article_usage() {
    let worker = FakeWorker::start();
    let mut narration = worker
        .tts
        .synthesize_narration(Arc::new(article_request()), ARTICLE.into())
        .expect("admit narration");
    assert_audio(&mut narration, FIRST).await;
    let failure = timeout(EVENT_LIMIT, narration.next_event())
        .await
        .expect("interrupted narration hung");
    assert!(
        matches!(failure, Err(Error::WorkerInterrupted(_))),
        "{ARTICLE}: got {failure:?}, want WorkerInterrupted"
    );
    worker.wait_for_restart().await;
    assert_eq!(worker.requests().len(), 2, "{ARTICLE}: expected no replay");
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
    assert_eq!(audio.sample_rate, 24_000, "rate for samples {expected:?}");
    assert_eq!(
        audio.samples, expected,
        "piece samples after worker response"
    );
}

async fn assert_completed(synthesis: &mut Synthesis, expected: u64) {
    let event = next(synthesis).await;
    assert!(
        matches!(event, Some(Event::Completed { samples }) if samples == expected),
        "expected completion with {expected} samples, received {event:?}"
    );
    let after = next(synthesis).await;
    assert!(
        after.is_none(),
        "after {expected} samples got {after:?}, want end"
    );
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
