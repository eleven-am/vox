use super::*;

#[cfg(unix)]
#[tokio::test]
async fn malformed_replies_reap_the_worker_and_the_next_request_recovers() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("annotation-bridge");
    std::fs::write(&script, r#"
printf '{"ready":true}\n'
while IFS= read -r line; do
    case "$line" in
        *wrong*) printf '{"entities":[{"type":"PERSON","text":"wrong","start_char":0,"end_char":100}],"topics":[]}\n' ;;
        *) printf '{"entities":[],"topics":["test"]}\n' ;;
    esac
done
"#).unwrap();
    let analyzer = Analyzer::start("/bin/sh".into(), script).await.unwrap();
    assert!(matches!(
        analyzer.annotate("wrong", "en").await,
        Err(Error::Unavailable)
    ));
    assert!(analyzer.process.lock().await.is_none());
    let annotation = analyzer.annotate("works", "en").await.unwrap();
    assert_eq!(annotation.topics, ["test"]);
    analyzer.shutdown().await;
}

#[tokio::test]
async fn annotation_rejects_excess_input_and_never_queues_behind_an_active_request() {
    let analyzer = Arc::new(Analyzer::new("unused".into(), "unused".into(), None));
    let oversized = "x".repeat(MAX_TEXT_BYTES + 1);
    assert!(matches!(
        analyzer.annotate(&oversized, "en").await,
        Err(Error::Invalid(_))
    ));
    let permit = analyzer.slot.try_acquire().unwrap();
    assert!(matches!(
        analyzer.annotate("text", "en").await,
        Err(Error::Busy)
    ));
    drop(permit);
    analyzer.shutdown().await;
    assert!(matches!(
        analyzer.annotate("text", "en").await,
        Err(Error::Unavailable)
    ));
}

#[cfg(unix)]
#[tokio::test]
async fn live_annotation_timeout_does_not_release_the_worker_while_it_is_still_busy() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("slow-annotation-bridge");
    std::fs::write(
        &script,
        r#"
printf '{"ready":true}\n'
while IFS= read -r line; do
    case "$line" in
        *slow*) while [ ! -f "${0}.gate" ]; do sleep 0.01; done ;;
    esac
    printf '{"entities":[],"topics":["test"]}\n'
done
"#,
    )
    .unwrap();
    let gate = directory.path().join("slow-annotation-bridge.gate");
    let analyzer = Analyzer::start("/bin/sh".into(), script).await.unwrap();
    let deadline = Instant::now() + Duration::from_millis(30);
    let result = analyzer.annotate_live("slow", "en", deadline).await;
    assert!(result.topics.is_empty());
    assert!(matches!(
        analyzer.annotate("next", "en").await,
        Err(Error::Busy)
    ));
    std::fs::write(gate, "ready\n").unwrap();
    timeout(Duration::from_secs(2), async {
        while analyzer.slot.available_permits() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        analyzer.annotate("next", "en").await.unwrap().topics,
        ["test"]
    );
    analyzer.shutdown().await;
}

#[tokio::test]
#[ignore = "requires the locally staged Vox annotation model"]
async fn staged_analyzers_return_python_entity_spans_through_the_rust_bridge() {
    let analyzer = Analyzer::start(
        std::env::var_os("VOX_ANNOTATION_PYTHON").unwrap().into(),
        std::env::var_os("VOX_ANNOTATION_BRIDGE").unwrap().into(),
    )
    .await
    .unwrap();
    let text = "Paris is in France. Email me at contact@example.com.";
    let annotation = analyzer.annotate(text, "en").await.unwrap();
    let email = annotation
        .entities
        .iter()
        .find(|entity| entity.kind == "EMAIL")
        .unwrap();
    assert_eq!(email.text, "contact@example.com");
    assert_eq!(
        &text[email.start_char as usize..email.end_char as usize],
        email.text
    );
    assert!(annotation
        .entities
        .iter()
        .any(|entity| entity.kind == "LOCATION" && entity.text == "Paris"));
    let fallback = analyzer
        .annotate("é Contact contact@example.com.", "ja")
        .await
        .unwrap();
    assert_eq!(fallback.entities.len(), 1);
    assert_eq!(fallback.entities[0].start_char, 10);
    assert_eq!(fallback.entities[0].text, "contact@example.com");
    assert!(fallback.topics.is_empty());
    analyzer.shutdown().await;
}
