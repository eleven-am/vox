//! Article synthesis with one replay per interrupted, unpublished piece.
use std::sync::Arc;
use vox_runtime::cuda::recovery::{Attempt, Readiness};

use super::{Kokoro, KokoroPiece};
use crate::{
    service::{PieceJob, Renderer},
    Error, Pcm, Request, Result, Synthesis, Tts, Usage,
};

impl Tts<Kokoro> {
    /// Retries each interrupted article piece once before publishing its audio.
    /// Fails if the replacement is unavailable or the replay fails.
    pub fn synthesize_article(&self, request: Request, text: String) -> Result<Synthesis> {
        if request.usage != Usage::Article {
            return Err(Error::Invalid("article synthesis requires article usage"));
        }
        let ready = self.adapter().ok_or(Error::Closed)?.readiness();
        self.inline(Arc::new(request), text, Article(ready))
    }
}

struct Article(Readiness);

impl Renderer<Kokoro> for Article {
    /// Waits outside the GPU lane. Only a complete, validated piece reaches publication.
    async fn render(&self, job: PieceJob<'_, Kokoro>, piece: KokoroPiece) -> Result<Pcm> {
        self.0
            .clone()
            .retry_once(
                piece,
                |input, attempt| {
                    let job = &job;
                    async move {
                        let pcm = job
                            .run(move |adapter| async move {
                                adapter.render_piece(input, attempt).await
                            })
                            .await?;
                        if attempt == Attempt::Replay {
                            tracing::info!(
                                "Recovered an interrupted article piece after worker restart"
                            );
                        }
                        Ok(pcm)
                    }
                },
                |error| matches!(error, Error::WorkerInterrupted(_)),
            )
            .await
    }
}
