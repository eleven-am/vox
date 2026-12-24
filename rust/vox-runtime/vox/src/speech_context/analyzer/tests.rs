use std::{path::Path, sync::Arc, time::Duration};

use serde_json::json;
use tokio::{sync::oneshot, time::Instant};
use vox_stt::ContextAudio;

use super::{Analyzer, Context, Pending};
use crate::{
    grpc::struct_json,
    speech_context::model_fixtures::{context_models_dir, models_dir, read_clip},
};

const SIREN_CLIP: &str = "ced/8.wav";
const SPEECH_CLIP: &str = "sense/en.wav";
const PATIENCE: Duration = Duration::from_secs(30);
/// Far below the 35 s an uncancelled analysis of the long recording takes in
/// a debug build, so a slot freed within it was freed by cancellation.
const CANCELLATION_LIMIT: Duration = Duration::from_secs(5);
const REFUSAL_LIMIT: Duration = Duration::from_secs(1);
const LONG_RECORDING_SECONDS: usize = 300;

async fn started_analyzer(models: &Path) -> Arc<Analyzer> {
    Analyzer::start(&context_models_dir(models)).await.unwrap()
}

fn live_audio(models: &Path, clip: &str) -> ContextAudio {
    pcm_audio(read_clip(models, clip))
}

fn long_live_audio(models: &Path, clip: &str) -> ContextAudio {
    let clip = read_clip(models, clip);
    let repeats = LONG_RECORDING_SECONDS * 16_000 / clip.len() + 1;
    pcm_audio(clip.repeat(repeats))
}

fn pcm_audio(samples: Vec<f32>) -> ContextAudio {
    ContextAudio {
        start_sample: 16_000,
        pcm: samples
            .into_iter()
            .map(|sample| (sample * 32768.0) as i16)
            .collect(),
    }
}

fn payload(context: Context) -> serde_json::Value {
    struct_json(context.into_wire())
}

async fn delivered(pending: &mut Pending) -> serde_json::Value {
    payload(Pending::ready(Some(pending)).await)
}

/// The status of a submission refused because the analyzer was busy or shut
/// down: it fails at once, long before its budget.
async fn refused_status(pending: &mut Pending) -> serde_json::Value {
    let context = tokio::time::timeout(REFUSAL_LIMIT, Pending::ready(Some(pending)))
        .await
        .expect("a refused submission fails at once instead of at its deadline");
    payload(context)["status"].clone()
}

async fn wait_for_free_slot(analyzer: &Analyzer) {
    tokio::time::timeout(CANCELLATION_LIMIT, async {
        while analyzer.slot.available_permits() == 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the cancelled analysis stops and frees the slot");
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
#[ignore = "requires VOX_CONTEXT_MODELS"]
async fn a_turn_is_analysed_by_both_models_and_placed_at_its_session_time() {
    let models = models_dir();
    let analyzer = started_analyzer(&models).await;
    let mut pending = analyzer.submit(Some(live_audio(&models, SIREN_CLIP)), PATIENCE);
    let context = delivered(&mut pending).await;

    assert_eq!(context["status"], "complete", "{context}");
    let siren = context["sounds"]
        .as_array()
        .and_then(|sounds| sounds.iter().find(|span| span["label"] == "siren"))
        .unwrap_or_else(|| panic!("no siren span in {context}"));
    assert!(siren["start_ms"].as_u64().unwrap() >= 1000, "{context}");
    analyzer.shutdown();
}

#[tokio::test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
async fn plain_speech_is_neutral_with_no_vocal_or_sound_labels() {
    let models = models_dir();
    let analyzer = started_analyzer(&models).await;
    let mut pending = analyzer.submit(Some(live_audio(&models, SPEECH_CLIP)), PATIENCE);
    let context = delivered(&mut pending).await;

    assert_eq!(context["status"], "complete", "{context}");
    assert_eq!(
        context["emotions"]
            .as_array()
            .map(|spans| spans.iter().map(|span| span["label"].clone()).collect()),
        Some(vec![json!("neutral")]),
        "{context}"
    );
    assert_eq!(context["vocal"], json!([]), "{context}");
    assert_eq!(context["sounds"], json!([]), "{context}");
    analyzer.shutdown();
}

#[tokio::test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
async fn a_submission_while_one_is_in_flight_fails_at_once() {
    let models = models_dir();
    let analyzer = started_analyzer(&models).await;
    let mut first = analyzer.submit(Some(live_audio(&models, SIREN_CLIP)), PATIENCE);
    let mut second = analyzer.submit(Some(live_audio(&models, SIREN_CLIP)), PATIENCE);
    assert_eq!(refused_status(&mut second).await, "failed");
    assert_eq!(delivered(&mut first).await["status"], "complete");
    wait_for_free_slot(&analyzer).await;
    let mut next = analyzer.submit(Some(live_audio(&models, SIREN_CLIP)), PATIENCE);
    assert_eq!(delivered(&mut next).await["status"], "complete");
    analyzer.shutdown();
}

#[tokio::test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
async fn no_audio_gives_a_failed_context() {
    let models = models_dir();
    let analyzer = started_analyzer(&models).await;
    let mut pending = analyzer.submit_live(None);
    assert_eq!(refused_status(&mut pending).await, "failed");
    assert_eq!(
        payload(analyzer.analyze_recording(None).await)["status"],
        "failed"
    );
    analyzer.shutdown();
}

#[tokio::test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
async fn an_analysis_cancelled_at_its_deadline_frees_the_slot_for_the_next_turn() {
    let models = models_dir();
    let analyzer = started_analyzer(&models).await;
    let mut late = analyzer.submit(
        Some(long_live_audio(&models, SIREN_CLIP)),
        Duration::from_millis(300),
    );
    assert_eq!(delivered(&mut late).await["status"], "failed");

    wait_for_free_slot(&analyzer).await;
    let mut next = analyzer.submit(Some(live_audio(&models, SIREN_CLIP)), PATIENCE);
    assert_eq!(delivered(&mut next).await["status"], "complete");
    analyzer.shutdown();
}

#[tokio::test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
async fn shutdown_fails_the_analysis_in_flight_and_stops_its_thread() {
    let models = models_dir();
    let analyzer = started_analyzer(&models).await;
    let mut in_flight = analyzer.submit(Some(long_live_audio(&models, SIREN_CLIP)), PATIENCE);
    tokio::time::sleep(Duration::from_millis(200)).await;
    analyzer.shutdown();

    assert_eq!(delivered(&mut in_flight).await["status"], "failed");
    wait_for_free_slot(&analyzer).await;
}

#[tokio::test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
async fn after_shutdown_submissions_are_refused() {
    let models = models_dir();
    let analyzer = started_analyzer(&models).await;
    analyzer.shutdown();
    let mut refused = analyzer.submit(Some(live_audio(&models, SIREN_CLIP)), PATIENCE);
    assert_eq!(refused_status(&mut refused).await, "failed");
    assert_eq!(
        payload(analyzer.analyze_recording(None).await)["status"],
        "failed"
    );
}
