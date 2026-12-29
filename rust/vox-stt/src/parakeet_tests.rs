use std::fs;

use super::*;
use crate::{
    scheduler::{Scheduler, Work},
    Limits,
};

#[test]
fn an_overrunning_token_is_clipped_without_losing_other_durations() {
    let mut result = Recognition {
        text: "hello world".into(),
        tokens: vec!["hello".into(), " world".into()],
        offsets: vec![0, 320],
        durations: vec![240, 640],
    };
    result.validate_token_durations(800);
    assert_eq!(
        result.durations,
        [240, 480],
        "offsets [0, 320], durations [240, 640], window 800"
    );
}

#[test]
fn a_mismatched_duration_count_preserves_the_transcript_without_word_ends() {
    let mut result = Recognition {
        text: "hello".into(),
        tokens: vec!["hello".into()],
        offsets: vec![320],
        durations: vec![240, 240],
    };
    result.validate_token_durations(800);
    assert_eq!(
        result.durations,
        Vec::<u32>::new(),
        "two durations for one token"
    );
    assert!(valid_result(&result, 800));
    assert_eq!(result.text, "hello");
}

fn restarting_decoder(directory: &tempfile::TempDir) -> Config {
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
    Config {
        cuda_worker: "/bin/sh".into(),
        cuda_device: 0,
        parakeet_directory: script,
        silero_model: directory.path().into(),
        cuda_warmup_wav: directory.path().into(),
        limits: Limits::default(),
    }
}

#[tokio::test]
async fn successful_decode_rearms_restart_without_allowing_a_crash_loop() {
    let directory = tempfile::tempdir().unwrap();
    let config = restarting_decoder(&directory);
    let gpu = vox_runtime::Gpu::start().unwrap();
    let worker = gpu
        .prepare(vox_runtime::Engine::Recognition, async move {
            CudaWorker::start(&config).await
        })
        .unwrap()
        .unwrap();
    let ready = worker.readiness();
    let directory_path = directory.path();

    let scheduler = Scheduler::start_with_readiness(
        gpu,
        Limits::default(),
        Some(ready.clone()),
        move |audio, attempt| worker.recognize(audio, attempt),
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
                while ready.is_ready() {
                    tokio::task::yield_now().await;
                }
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
    assert!(
        matches!(third, Err(Error::WorkerInterrupted(_))),
        "second failure of the same window: got {third:?}, want interruption"
    );
    timeout(Duration::from_secs(3), async {
        while !ready.is_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("replacement after interrupted replay");
    assert_eq!(
        fs::read_to_string(directory_path.join("starts")).unwrap(),
        "5\n",
        "replay failure should replace the worker once"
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
        move |audio, attempt| worker.recognize(audio, attempt),
    );

    for _ in 0..2 {
        let mut recording = scheduler.admit(Work::Recording).unwrap();
        let result = timeout(
            Duration::from_secs(5),
            recording.decode_recording(vec![0.2]),
        )
        .await
        .unwrap();
        assert!(matches!(result, Err(Error::Rejected(_))), "{result:?}");
        assert!(ready.is_ready());
        assert!(scheduler.load().available);
    }
    assert_eq!(
        fs::read_to_string(directory.path().join("starts")).unwrap(),
        "start\n"
    );
}

#[tokio::test]
async fn exhausted_parakeet_budget_wakes_waiters_without_the_restart_timeout() {
    let directory = tempfile::tempdir().expect("create Parakeet fixture");
    let script = directory.path().join("decoder");
    fs::write(
        &script,
        r#"
printf '%s\n' 'vox: cuda startup complete' >&2
printf '%s\n' '{"status":"ready"}'
dd bs=1 count=8 of=/dev/null 2>/dev/null
exit 1
"#,
    )
    .expect("write crashing worker");
    let config = Config {
        cuda_worker: "/bin/sh".into(),
        cuda_device: 0,
        parakeet_directory: script,
        silero_model: directory.path().into(),
        cuda_warmup_wav: directory.path().into(),
        limits: Limits::default(),
    };
    let worker = CudaWorker::start(&config)
        .await
        .expect("start crashing worker");
    let ready = worker.readiness();
    let decode = || worker.recognize(Arc::new(vec![0.1]), Attempt::Initial);
    let first = decode().await;
    assert!(
        matches!(first, Err(Error::WorkerInterrupted(_))),
        "first exit: got {first:?}, want restart"
    );
    timeout(Duration::from_secs(3), async {
        while !ready.is_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("first replacement");
    let second = decode().await;
    assert!(
        matches!(second, Err(Error::Model(_))),
        "second independent exit: got {second:?}, want exhausted budget"
    );
    let outcome = timeout(
        Duration::from_secs(1),
        ready.retry_once((), |(), _| async { Err::<(), _>("interrupted") }, |_| true),
    )
    .await
    .expect("denied restart left Parakeet waiters blocked");
    assert_eq!(
        outcome,
        Err("interrupted"),
        "denied restart should preserve the error"
    );
}
