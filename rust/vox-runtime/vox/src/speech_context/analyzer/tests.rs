use std::time::Duration;

use serde_json::json;
use tokio::{
    process::Command,
    sync::oneshot,
    time::{timeout, Instant},
};
use vox_stt::{ContextAudio, SAMPLE_RATE};

use super::{Analyzer, Context, Pending, REQUEST_DEADLINE};
use crate::grpc::struct_json;

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires locally staged SenseVoice and YAMNet assets"]
async fn staged_analyzers_return_a_context_through_the_rust_bridge() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("speech.wav");
    assert!(Command::new("espeak-ng")
        .arg("-w")
        .arg(&source)
        .arg("This recording checks the Vox speech context pipeline.")
        .status()
        .await
        .unwrap()
        .success());
    let audio = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&source)
        .args(["-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"])
        .output()
        .await
        .unwrap();
    assert!(audio.status.success());
    let pcm: Vec<_> = audio
        .stdout
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes(pair.try_into().unwrap()))
        .collect();
    assert!(pcm.len() > SAMPLE_RATE as usize);
    let analyzer = Analyzer::start(
        std::env::var_os("VOX_SPEECH_CONTEXT_PYTHON")
            .unwrap()
            .into(),
        std::env::var_os("VOX_SPEECH_CONTEXT_BRIDGE")
            .unwrap()
            .into(),
    )
    .await
    .unwrap();
    let mut pending = analyzer.submit(
        Some(ContextAudio {
            start_sample: u64::from(SAMPLE_RATE),
            pcm,
        }),
        REQUEST_DEADLINE,
    );
    let context = Pending::ready(Some(&mut pending)).await;
    let payload = struct_json(context.into_wire());
    assert_eq!(payload["status"], "complete", "{payload}");
    assert_eq!(payload["schema_version"], 2);
    for field in ["emotions", "vocal", "sounds"] {
        assert!(payload[field].is_array(), "{payload}");
    }
    analyzer.shutdown().await;
}

#[tokio::test]
async fn an_expired_analysis_delivers_failure_without_waiting_for_the_worker() {
    let (sender, receiver) = oneshot::channel();
    let mut pending = Pending {
        receiver,
        deadline: Instant::now(),
    };
    let delivered = tokio::time::timeout(
        Duration::from_millis(100),
        Pending::ready(Some(&mut pending)),
    )
    .await
    .unwrap();
    assert_eq!(
        struct_json(delivered.into_wire()),
        json!({
            "schema_version": 2, "status": "failed", "unavailable": ["speaker", "sounds"]
        })
    );
    drop(sender);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn context_bridge_has_one_in_flight_job_and_reuses_the_worker() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("bridge");
    std::fs::write(
        &script,
        r#"
printf '{"ready":true}\n'
while IFS= read -r line; do
printf '{"schema_version":2,"status":"complete","emotions":[],"vocal":[],"sounds":[]}\n'
done
"#,
    )
    .unwrap();
    let analyzer = Analyzer::start("/bin/sh".into(), script).await.unwrap();
    let audio = || {
        Some(ContextAudio {
            start_sample: 16_000,
            pcm: vec![0; 320],
        })
    };
    let mut first = analyzer.submit_live(audio());
    let mut second = analyzer.submit_live(audio());
    assert_eq!(status(Pending::ready(Some(&mut second)).await), "failed");
    assert_eq!(status(Pending::ready(Some(&mut first)).await), "complete");
    let mut next = analyzer.submit_live(audio());
    assert_eq!(status(Pending::ready(Some(&mut next)).await), "complete");
}

#[cfg(unix)]
#[tokio::test]
async fn shutdown_reaps_the_bridge_while_waiting_for_a_reply() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("bridge");
    std::fs::write(
        &script,
        r#"
printf '{"ready":true}\n'
IFS= read -r line
IFS= read -r line
"#,
    )
    .unwrap();
    let analyzer = Analyzer::start("/bin/sh".into(), script).await.unwrap();
    let audio = || {
        Some(ContextAudio {
            start_sample: 0,
            pcm: vec![0; 320],
        })
    };
    let mut pending = analyzer.submit(audio(), Duration::ZERO);
    assert_eq!(status(Pending::ready(Some(&mut pending)).await), "failed");
    assert_eq!(analyzer.slot.available_permits(), 0);
    let mut skipped = analyzer.submit_live(audio());
    assert_eq!(status(Pending::ready(Some(&mut skipped)).await), "failed");
    timeout(Duration::from_secs(3), analyzer.shutdown())
        .await
        .unwrap();
    assert!(analyzer.process.lock().await.is_none());
    assert_eq!(status(Pending::ready(Some(&mut pending)).await), "failed");
    assert_eq!(status(analyzer.analyze_recording(None).await), "failed");
}

#[cfg(unix)]
#[tokio::test]
async fn a_worker_request_timeout_reaps_the_bridge_and_allows_the_next_analysis() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("bridge");
    std::fs::write(
        &script,
        r#"
if [ ! -e "$0.started" ]; then
: > "$0.started"
printf '{"ready":true}\n'
IFS= read -r line
IFS= read -r line
else
printf '{"ready":true}\n'
IFS= read -r line
printf '{"schema_version":2,"status":"complete","emotions":[],"vocal":[],"sounds":[]}\n'
fi
"#,
    )
    .unwrap();
    let analyzer =
        Analyzer::start_with_deadline("/bin/sh".into(), script, Duration::from_millis(100))
            .await
            .unwrap();
    let audio = || {
        Some(ContextAudio {
            start_sample: 0,
            pcm: vec![0; 320],
        })
    };
    let budget = Duration::from_secs(3);
    let mut first = analyzer.submit(audio(), budget);
    assert_eq!(status(Pending::ready(Some(&mut first)).await), "failed");
    assert!(analyzer.process.lock().await.is_none());
    let mut next = analyzer.submit(audio(), budget);
    assert_eq!(status(Pending::ready(Some(&mut next)).await), "complete");
    analyzer.shutdown().await;
}

fn status(context: Context) -> serde_json::Value {
    struct_json(context.into_wire())["status"].clone()
}
