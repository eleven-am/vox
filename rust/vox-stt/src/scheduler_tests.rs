use std::{sync::mpsc, time::Duration};
use tokio::{
    sync::oneshot,
    task,
    time::{sleep, timeout},
};

use super::*;

fn recognized(audio: &[f32]) -> Result<Recognition> {
    Ok(Recognition {
        text: audio[0].to_string(),
        tokens: Vec::new(),
        offsets: Vec::new(),
        durations: Vec::new(),
    })
}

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
async fn spoken_prefix_skips_a_busy_gpu_and_has_only_one_admission() {
    let gpu = Gpu::start().unwrap();
    let scheduler = Scheduler::start_on(gpu.clone(), Limits::default(), |audio| async move {
        recognized(&audio)
    });
    let mut prefix = scheduler.admit(Work::SpokenPrefix).unwrap();
    assert!(matches!(
        scheduler.admit(Work::SpokenPrefix),
        Err(Error::Busy)
    ));
    assert_eq!(prefix.decode(vec![0.25]).await.unwrap().text, "0.25");
    drop(prefix);
    let (ready, running) = oneshot::channel();
    let (release, wait) = oneshot::channel();
    let reply = task::spawn(async move {
        gpu.run(Engine::Synthesis, Class::ReplyOpening, 1, async {
            ready.send(()).unwrap();
            wait.await.unwrap();
        })
        .await
        .unwrap();
    });
    running.await.unwrap();
    assert!(matches!(
        scheduler.admit(Work::SpokenPrefix),
        Err(Error::Busy)
    ));
    release.send(()).unwrap();
    reply.await.unwrap();
}

#[tokio::test]
async fn live_finals_run_before_waiting_recordings_without_starving_them() {
    let limits = Limits {
        recordings: 2,
        live_sessions: 4,
        ..Limits::default()
    };
    let (blocked, started) = oneshot::channel();
    let (release, resume) = mpsc::channel();
    let (report, mut reports) = tokio::sync::mpsc::unbounded_channel();
    let scheduler = Scheduler::start(limits, move || {
        let mut first = Some(blocked);
        Ok(move |audio: &[f32]| {
            if let Some(first) = first.take() {
                first.send(()).unwrap();
                resume.recv_timeout(Duration::from_secs(3)).unwrap();
            }
            report.send(audio[0] as u32).unwrap();
            recognized(audio)
        })
    })
    .unwrap();
    let mut jobs = Vec::new();
    let mut first = scheduler.admit(Work::Recording).unwrap();
    jobs.push(task::spawn(async move { first.decode(vec![0.0]).await }));
    timeout(Duration::from_secs(3), started)
        .await
        .unwrap()
        .unwrap();
    for (index, work) in [
        Work::Recording,
        Work::Live,
        Work::Live,
        Work::Live,
        Work::Live,
    ]
    .into_iter()
    .enumerate()
    {
        let mut admission = scheduler.admit(work).unwrap();
        jobs.push(task::spawn(async move {
            admission.decode(vec![(index + 1) as f32]).await
        }));
        wait_until(|| scheduler.load().pending_windows == index + 1).await;
    }
    assert!(matches!(scheduler.admit(Work::Live), Err(Error::Busy)));
    release.send(()).unwrap();
    for expected in [0, 2, 3, 4, 1, 5] {
        assert_eq!(
            timeout(Duration::from_secs(3), reports.recv())
                .await
                .unwrap(),
            Some(expected)
        );
    }
    for job in jobs {
        job.await.unwrap().unwrap();
    }
    assert_eq!(scheduler.load().pending_samples, 0);
}

#[tokio::test]
async fn cancelling_queued_work_frees_it_but_running_work_keeps_its_slot() {
    let limits = Limits {
        recordings: 1,
        live_sessions: 1,
        ..Limits::default()
    };
    let (blocked, started) = oneshot::channel();
    let (release, resume) = mpsc::channel();
    let scheduler = Scheduler::start(limits, move || {
        let mut first = Some(blocked);
        Ok(move |audio: &[f32]| {
            first.take().unwrap().send(()).unwrap();
            resume.recv_timeout(Duration::from_secs(3)).unwrap();
            recognized(audio)
        })
    })
    .unwrap();
    let mut recording = scheduler.admit(Work::Recording).unwrap();
    let active = task::spawn(async move { recording.decode(vec![0.0; 5]).await });
    timeout(Duration::from_secs(3), started)
        .await
        .unwrap()
        .unwrap();
    let mut live = scheduler.admit(Work::Live).unwrap();
    let queued = task::spawn(async move { live.decode(vec![0.0; 3]).await });
    wait_until(|| scheduler.load().pending_samples == 3).await;
    queued.abort();
    active.abort();
    assert!(queued.await.unwrap_err().is_cancelled());
    assert!(active.await.unwrap_err().is_cancelled());
    assert_eq!(scheduler.load().pending_samples, 0);
    assert_eq!(scheduler.load().decoding_samples, 5);
    assert!(scheduler.admit(Work::Live).is_ok());
    assert!(matches!(scheduler.admit(Work::Recording), Err(Error::Busy)));
    release.send(()).unwrap();
    wait_until(|| scheduler.load().recordings == 0).await;
}
