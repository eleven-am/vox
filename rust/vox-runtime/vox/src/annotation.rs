use std::{io, path::PathBuf, sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use tokio::{
    sync::{Mutex, Semaphore},
    time::{timeout, timeout_at, Instant},
};

use crate::{speech::Error, speech_context::Bridge};

const MAX_TEXT_BYTES: usize = 64 * 1024;
const DEADLINE: Duration = Duration::from_secs(8);

pub(crate) struct Analyzer {
    python: PathBuf,
    script: PathBuf,
    process: Mutex<Option<Bridge>>,
    slot: Arc<Semaphore>,
}

#[derive(Serialize)]
struct Request {
    text: String,
    language: String,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Annotation {
    pub entities: Vec<Entity>,
    pub topics: Vec<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Entity {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
    pub start_char: u32,
    pub end_char: u32,
}

impl From<Entity> for crate::grpc::wire::Entity {
    fn from(entity: Entity) -> Self {
        Self {
            r#type: entity.kind,
            text: entity.text,
            start_char: entity.start_char,
            end_char: entity.end_char,
        }
    }
}

impl From<crate::grpc::wire::Entity> for Entity {
    fn from(entity: crate::grpc::wire::Entity) -> Self {
        Self {
            kind: entity.r#type,
            text: entity.text,
            start_char: entity.start_char,
            end_char: entity.end_char,
        }
    }
}

impl Analyzer {
    pub(crate) async fn start(python: PathBuf, script: PathBuf) -> io::Result<Arc<Self>> {
        let process = Self::open_bridge(&python, &script).await?;
        Ok(Arc::new(Self::new(python, script, Some(process))))
    }

    fn new(python: PathBuf, script: PathBuf, process: Option<Bridge>) -> Self {
        Self {
            python,
            script,
            process: Mutex::new(process),
            slot: Arc::new(Semaphore::new(1)),
        }
    }

    async fn open_bridge(python: &std::path::Path, script: &std::path::Path) -> io::Result<Bridge> {
        Bridge::start(python, script).await.map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Annotation worker startup failed: {error}"),
            )
        })
    }

    pub(crate) async fn annotate(
        self: &Arc<Self>,
        text: &str,
        language: &str,
    ) -> Result<Annotation, Error> {
        if text.len() > MAX_TEXT_BYTES || language.len() > 64 {
            return Err(Error::Invalid(
                "Text or language exceeds the annotation limit",
            ));
        }
        if text.trim().is_empty() {
            return Ok(Annotation::default());
        }
        let slot = Arc::clone(&self.slot).try_acquire_owned().map_err(|_| {
            if self.slot.is_closed() {
                Error::Unavailable
            } else {
                Error::Busy
            }
        })?;
        let analyzer = Arc::clone(self);
        let request = Request {
            text: text.into(),
            language: language.into(),
        };
        tokio::spawn(async move {
            let _slot = slot;
            analyzer.request(request).await
        })
        .await
        .map_err(|_| Error::Internal)?
    }

    pub(crate) async fn annotate_live(
        self: &Arc<Self>,
        text: &str,
        language: &str,
        deadline: Instant,
    ) -> Annotation {
        if Instant::now() >= deadline {
            return Annotation::default();
        }
        timeout_at(deadline, self.annotate(text, language))
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default()
    }

    async fn request(&self, request: Request) -> Result<Annotation, Error> {
        let mut process = self.process.lock().await;
        if self.slot.is_closed() {
            return Err(Error::Unavailable);
        }
        if process.is_none() {
            *process = Some(
                Self::open_bridge(&self.python, &self.script)
                    .await
                    .map_err(|_| Error::Unavailable)?,
            );
        }
        let bridge = process.as_mut().ok_or(Error::Unavailable)?;
        let reply = timeout(DEADLINE, bridge.request::<Annotation>(&request)).await;
        match reply {
            Ok(Ok(annotation)) if annotation.valid(&request.text) => Ok(annotation),
            _ => {
                bridge.stop().await;
                *process = None;
                Err(Error::Unavailable)
            }
        }
    }

    pub(crate) async fn shutdown(&self) {
        self.slot.close();
        if let Some(mut bridge) = self.process.lock().await.take() {
            bridge.stop().await;
        }
    }
}

impl Annotation {
    fn valid(&self, text: &str) -> bool {
        if self.topics.len() > 10 || self.topics.iter().any(|topic| topic.is_empty()) {
            return false;
        }
        if self.entities.is_empty() {
            return true;
        }
        let boundaries: Vec<_> = text
            .char_indices()
            .map(|(index, _)| index)
            .chain([text.len()])
            .collect();
        self.entities.iter().all(|entity| {
            !entity.kind.is_empty()
                && !entity.text.is_empty()
                && entity.start_char < entity.end_char
                && boundaries
                    .get(entity.start_char as usize)
                    .zip(boundaries.get(entity.end_char as usize))
                    .and_then(|(&start, &end)| text.get(start..end))
                    .is_some_and(|span| span == entity.text)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_indices_are_unicode_character_offsets() {
        let annotation: Annotation = serde_json::from_str(r#"{"entities":[{"type":"PERSON","text":"Zoë","start_char":2,"end_char":5}],"topics":[]}"#).unwrap();
        assert!(annotation.valid("é Zoë"));
        assert!(!annotation.valid("é Zo"));
        assert!(!annotation.valid("é Ana"));
    }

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
}
