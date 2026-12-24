use std::{path::PathBuf, time::Duration};

use serde_json::json;
use tokio::{sync::oneshot, time::Instant};
use vox_stt::ContextAudio;

use super::{Analyzer, Context, Pending};
use crate::{
    grpc::struct_json,
    speech_context::model_fixtures::{models_dir, read_clip},
};

const SIREN_CLIP: &str = "ced/8.wav";
const SPEECH_CLIP: &str = "sense/en.wav";
const PATIENCE: Duration = Duration::from_secs(30);

fn models_directory() -> Option<(PathBuf, PathBuf)> {
    let models = models_dir()?;
    Some((models.join("speech-context"), models))
}

fn live_audio(models: &std::path::Path, clip: &str) -> Option<ContextAudio> {
    Some(ContextAudio {
        start_sample: 16_000,
        pcm: read_clip(models, clip)
            .into_iter()
            .map(|sample| (sample * 32768.0) as i16)
            .collect(),
    })
}

fn payload(context: Context) -> serde_json::Value {
    struct_json(context.into_wire())
}

async fn wait_for_free_slot(analyzer: &Analyzer) {
    tokio::time::timeout(Duration::from_secs(30), async {
        while analyzer.slot.available_permits() == 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the abandoned analysis finishes");
}

#[tokio::test]
async fn an_expired_analysis_delivers_failure_without_waiting_for_the_analysis() {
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
        payload(delivered),
        json!({
            "schema_version": 2, "status": "failed", "unavailable": ["speaker", "sounds"]
        })
    );
    drop(sender);
}

#[tokio::test]
async fn starting_without_the_model_files_fails() {
    let empty = tempfile::tempdir().unwrap();
    assert!(Analyzer::start(empty.path()).await.is_err());
}

#[tokio::test]
async fn a_turn_is_analysed_by_both_models_and_placed_at_its_session_time() {
    let Some((directory, models)) = models_directory() else {
        return;
    };
    let analyzer = Analyzer::start(&directory).await.unwrap();
    let mut pending = analyzer.submit(live_audio(&models, SIREN_CLIP), PATIENCE);
    let context = payload(Pending::ready(Some(&mut pending)).await);

    assert_eq!(context["status"], "complete", "{context}");
    let siren = context["sounds"]
        .as_array()
        .and_then(|sounds| sounds.iter().find(|span| span["label"] == "siren"))
        .unwrap_or_else(|| panic!("no siren span in {context}"));
    assert!(siren["start_ms"].as_u64().unwrap() >= 1000, "{context}");
    analyzer.shutdown();
}

#[tokio::test]
async fn speech_gets_a_speaker_track_even_when_no_label_applies() {
    let Some((directory, models)) = models_directory() else {
        return;
    };
    let analyzer = Analyzer::start(&directory).await.unwrap();
    let mut pending = analyzer.submit(live_audio(&models, SPEECH_CLIP), PATIENCE);
    let context = payload(Pending::ready(Some(&mut pending)).await);

    assert_eq!(context["status"], "complete", "{context}");
    for track in ["emotions", "vocal", "sounds"] {
        assert!(context[track].is_array(), "{context}");
    }
    analyzer.shutdown();
}

#[tokio::test]
async fn one_analysis_is_in_flight_and_the_next_waits_for_it() {
    let Some((directory, models)) = models_directory() else {
        return;
    };
    let analyzer = Analyzer::start(&directory).await.unwrap();
    let mut first = analyzer.submit(live_audio(&models, SIREN_CLIP), PATIENCE);
    let mut second = analyzer.submit(live_audio(&models, SIREN_CLIP), PATIENCE);
    assert_eq!(
        payload(Pending::ready(Some(&mut second)).await)["status"],
        "failed"
    );
    assert_eq!(
        payload(Pending::ready(Some(&mut first)).await)["status"],
        "complete"
    );
    wait_for_free_slot(&analyzer).await;
    let mut next = analyzer.submit(live_audio(&models, SIREN_CLIP), PATIENCE);
    assert_eq!(
        payload(Pending::ready(Some(&mut next)).await)["status"],
        "complete"
    );
    analyzer.shutdown();
}

#[tokio::test]
async fn no_audio_gives_a_failed_context() {
    let Some((directory, _)) = models_directory() else {
        return;
    };
    let analyzer = Analyzer::start(&directory).await.unwrap();
    let mut pending = analyzer.submit_live(None);
    assert_eq!(
        payload(Pending::ready(Some(&mut pending)).await)["status"],
        "failed"
    );
    assert_eq!(
        payload(analyzer.analyze_recording(None).await)["status"],
        "failed"
    );
    analyzer.shutdown();
}

#[tokio::test]
async fn a_missed_request_deadline_fails_while_the_analysis_still_holds_the_slot() {
    let Some((directory, models)) = models_directory() else {
        return;
    };
    let analyzer = Analyzer::start_with_deadline(&directory, Duration::from_millis(1))
        .await
        .unwrap();
    let mut late = analyzer.submit(live_audio(&models, SIREN_CLIP), PATIENCE);
    assert_eq!(
        payload(Pending::ready(Some(&mut late)).await)["status"],
        "failed"
    );
    assert_eq!(analyzer.slot.available_permits(), 0);
    let mut refused = analyzer.submit(live_audio(&models, SIREN_CLIP), PATIENCE);
    assert_eq!(
        payload(Pending::ready(Some(&mut refused)).await)["status"],
        "failed"
    );
    wait_for_free_slot(&analyzer).await;
    analyzer.shutdown();
}

#[tokio::test]
async fn shutdown_fails_the_analysis_in_flight_and_refuses_new_ones() {
    let Some((directory, models)) = models_directory() else {
        return;
    };
    let analyzer = Analyzer::start(&directory).await.unwrap();
    let mut in_flight = analyzer.submit(live_audio(&models, SIREN_CLIP), PATIENCE);
    analyzer.shutdown();
    assert_eq!(
        payload(Pending::ready(Some(&mut in_flight)).await)["status"],
        "failed"
    );
    let mut refused = analyzer.submit(live_audio(&models, SIREN_CLIP), PATIENCE);
    assert_eq!(
        payload(Pending::ready(Some(&mut refused)).await)["status"],
        "failed"
    );
    assert_eq!(
        payload(analyzer.analyze_recording(None).await)["status"],
        "failed"
    );
}
