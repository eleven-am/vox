//! Annotation and speech context attached to transcripts.

use std::time::Duration;

use super::{DetailedTranscript, Error};
use crate::{annotation::Annotation, speech_context, Vox};

/// How long a live transcript waits for its annotation and speech context.
pub(crate) const LIVE_METADATA_BUDGET: Duration = Duration::from_millis(750);

/// The annotation and speech context of one live transcript.
#[derive(Default)]
pub(crate) struct LiveMetadata {
    /// Entities and topics found in the transcript.
    pub annotation: Annotation,
    /// The speech context, when it was requested.
    pub context: Option<prost_types::Struct>,
}

impl LiveMetadata {
    /// Metadata for a transcript whose analysis could not run: no annotation,
    /// and a failed speech context when one was requested.
    pub(crate) fn unavailable(capture_context: bool) -> Self {
        Self {
            context: capture_context.then(|| speech_context::Context::failed().into_wire()),
            ..Self::default()
        }
    }
}

impl Vox {
    /// Waits for the speech context in `pending` and annotates `text` until
    /// `deadline`. A requested context with nothing pending is reported as
    /// failed; without an annotator the annotation is empty.
    pub(crate) async fn live_metadata(
        &self,
        text: &str,
        language: &str,
        mut pending: Option<speech_context::Pending>,
        capture_context: bool,
        deadline: tokio::time::Instant,
    ) -> LiveMetadata {
        let context = async {
            match pending.as_mut() {
                Some(pending) => Some(
                    speech_context::Pending::ready(Some(pending))
                        .await
                        .into_wire(),
                ),
                None => LiveMetadata::unavailable(capture_context).context,
            }
        };
        let annotation = async {
            match self.annotation.as_ref() {
                Some(analyzer) => analyzer.annotate_live(text, language, deadline).await,
                None => Annotation::default(),
            }
        };
        let (context, annotation) = tokio::join!(context, annotation);
        LiveMetadata {
            annotation,
            context,
        }
    }

    /// Annotates `text`; blank text has an empty annotation. Fails with
    /// [`Error::Unavailable`] when no annotator is configured.
    pub(crate) async fn annotate_text(
        &self,
        text: &str,
        language: &str,
    ) -> Result<Annotation, Error> {
        if text.trim().is_empty() {
            return Ok(Annotation::default());
        }
        self.annotation
            .as_ref()
            .ok_or(Error::Unavailable)?
            .annotate(text, language)
            .await
    }

    /// Annotates a recording's transcript in its language (default English),
    /// with an empty annotation when that fails.
    pub(crate) async fn annotate_recording(&self, transcript: &DetailedTranscript) -> Annotation {
        self.annotate_text(
            &transcript.text,
            transcript.language.as_deref().unwrap_or("en"),
        )
        .await
        .unwrap_or_default()
    }
}
