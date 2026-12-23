use std::time::Duration;
use tokio::{
    sync::{mpsc, oneshot},
    time::{sleep, timeout},
};

use super::*;

async fn wait_until(mut predicate: impl FnMut() -> bool) {
    timeout(Duration::from_secs(3), async {
        while !predicate() {
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn shared_lane_prioritizes_live_and_opening_audio_but_serves_waiting_articles() {
    let gpu = Gpu::start().unwrap();
    let (entered, running) = oneshot::channel();
    let (release, blocker) = oneshot::channel();
    let gate = gpu.clone();
    let active = tokio::spawn(async move {
        gate.run(Engine::Recognition, Class::Background, 1, async move {
            entered.send(()).unwrap();
            blocker.await.unwrap();
        })
        .await
        .unwrap();
    });
    timeout(Duration::from_secs(3), running)
        .await
        .unwrap()
        .unwrap();
    let (report, mut reports) = mpsc::unbounded_channel();
    let mut jobs = Vec::new();
    for (index, (engine, class)) in [
        (Engine::Synthesis, Class::Background),
        (Engine::Synthesis, Class::ReplyOpening),
        (Engine::Recognition, Class::LiveFinal),
        (Engine::Synthesis, Class::ReplyOpening),
        (Engine::Recognition, Class::LiveFinal),
    ]
    .into_iter()
    .enumerate()
    {
        let gate = gpu.clone();
        let report = report.clone();
        jobs.push(tokio::spawn(async move {
            gate.run(engine, class, 1, async move {
                report.send(index).unwrap();
            })
            .await
            .unwrap();
        }));
        wait_until(|| {
            gpu.load(Engine::Recognition).pending_jobs + gpu.load(Engine::Synthesis).pending_jobs
                == index + 1
        })
        .await;
    }
    release.send(()).unwrap();
    for expected in [2, 1, 4, 0, 3] {
        assert_eq!(
            timeout(Duration::from_secs(3), reports.recv())
                .await
                .unwrap(),
            Some(expected)
        );
    }
    active.await.unwrap();
    for job in jobs {
        job.await.unwrap();
    }
}

#[tokio::test]
async fn failed_synthesis_does_not_close_recognition() {
    let gpu = Gpu::start().unwrap();
    let failed = gpu
        .run(Engine::Synthesis, Class::ReplyOpening, 1, async {
            Err::<(), _>("worker died")
        })
        .await
        .unwrap();
    assert_eq!(failed, Err("worker died"));
    assert_eq!(
        gpu.run(Engine::Recognition, Class::LiveFinal, 1, async { "final" })
            .await
            .unwrap(),
        "final"
    );
}
