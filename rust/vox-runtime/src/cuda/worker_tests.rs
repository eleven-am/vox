use super::*;
use crate::cuda::stderr::{STDERR_LINE_CHARS, STDERR_TAIL_LINES};

#[cfg(target_os = "linux")]
#[tokio::test]
async fn detaching_the_reaper_does_not_hide_a_worker_before_exit() {
    let child = Command::new("sleep")
        .arg("1")
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let presence = WorkerPresence::default();
    let resident = presence.attach(child.id().unwrap());
    reap_in_background(&tokio::runtime::Handle::current(), child, resident);
    assert!(presence.snapshot(false).is_some());
    timeout(Duration::from_secs(5), async {
        while presence.snapshot(false).is_some() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn request_preserves_native_diagnostics_after_abrupt_exit() {
    let mut worker = Worker::start(
        Path::new("/bin/sh"),
        vec![
            "-c".into(),
            r#"
                printf 'vox: cuda startup complete\n' >&2
                printf '{"status":"ready"}\n'
                read request
                i=0
                while [ "$i" -lt 7 ]; do
                    printf 'setup %s\n' "$i" >&2
                    i=$((i + 1))
                done
                printf 'native allocation failed\n' >&2
                printf 'native context%016000d continuation\n' 0 >&2
                printf 'fatal runtime error: foreign exception\n' >&2
                exit 23
            "#
            .into(),
        ],
        0,
    )
    .await
    .unwrap();
    let error = worker.request_audio(b"request\n", 12).await.unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert!(error.to_string().contains("23"), "{error}");
    assert!(!error.to_string().contains("native allocation failed"));
    let tail = worker.stderr_tail.borrow();
    assert_eq!(tail.len(), STDERR_TAIL_LINES);
    assert_eq!(tail.front().unwrap(), "setup 2");
    assert_eq!(tail[STDERR_TAIL_LINES - 3], "native allocation failed");
    let context = &tail[STDERR_TAIL_LINES - 2];
    assert!(context.starts_with("native context"));
    assert!(!context.contains("continuation"));
    assert_eq!(context.len(), STDERR_LINE_CHARS);
    assert_eq!(
        tail.back().unwrap(),
        "fatal runtime error: foreign exception"
    );
}

const FAILING_DEVICE: u32 = 3;

#[cfg(unix)]
async fn failed_startup(measurement: io::Result<DeviceMemory>) -> io::Error {
    let Err(error) = Worker::start_measuring(
        Path::new("/bin/sh"),
        vec!["-c".into(), "printf 'ort abort\\n' >&2; exit 6".into()],
        FAILING_DEVICE,
        |device| async move {
            assert_eq!(device, FAILING_DEVICE);
            measurement
        },
    )
    .await
    else {
        panic!("a worker that exits during startup must fail to start");
    };
    error
}

#[cfg(unix)]
#[tokio::test]
async fn failed_startup_reports_the_exit_and_the_gpu_memory() {
    let error = failed_startup(Ok(DeviceMemory {
        free_bytes: 1010 * 1024 * 1024,
        total_bytes: 16303 * 1024 * 1024,
    }))
    .await;
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    let message = error.to_string();
    assert!(message.contains("exit status: 6"), "{message}");
    assert!(
        message.contains("GPU 3 had 1010 MiB free of 16303 MiB"),
        "{message}"
    );
    assert!(!message.contains("not yet reaped"), "{message}");
}

#[cfg(unix)]
#[tokio::test]
async fn failed_startup_says_when_the_gpu_memory_could_not_be_measured() {
    let error = failed_startup(Err(io::Error::other("nvidia-smi is not installed"))).await;
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    let message = error.to_string();
    assert!(message.contains("exit status: 6"), "{message}");
    assert!(
        message.contains("free memory on GPU 3 could not be measured: nvidia-smi is not installed"),
        "{message}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn the_worker_receives_its_arguments_then_the_device_then_the_startup_directory() {
    let directory = tempfile::tempdir().unwrap();
    let arguments = directory.path().join("arguments");
    let script = format!(
        "printf '%s|%s|%s' \"$0\" \"$1\" \"$2\" > {}",
        arguments.display()
    );
    let _ = Worker::start(
        Path::new("/bin/sh"),
        vec!["-c".into(), script.into(), "model".into()],
        3,
    )
    .await;
    let recorded = fs::read_to_string(&arguments).unwrap();
    let mut fields = recorded.split('|');
    assert_eq!(fields.next(), Some("model"));
    assert_eq!(fields.next(), Some("3"));
    assert!(Path::new(fields.next().unwrap()).is_absolute());
}
