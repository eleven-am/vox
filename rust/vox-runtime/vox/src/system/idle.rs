//! Freeing the memory of idle models.

use serde::Serialize;
use vox_tts::CHATTERBOX_MODEL;

use super::MemoryStatus;
use crate::Vox;

/// The answer to trimming idle memory: nothing trimmed, and the memory report.
#[derive(Serialize)]
pub(crate) struct TrimmedModels {
    trimmed: [&'static str; 0],
    memory: MemoryStatus,
}

/// The models unloaded for being idle, and the memory report after.
#[derive(Serialize)]
pub(crate) struct UnloadedModels {
    unloaded: Vec<&'static str>,
    memory: MemoryStatus,
}

impl Vox {
    /// Unloads Chatterbox when it is idle. Fails when unloading fails.
    pub(crate) async fn unload_idle_models(&self) -> Result<UnloadedModels, crate::speech::Error> {
        let mut unloaded = Vec::new();
        if let Some(engine) = self.tts.chatterbox() {
            if engine.evict_idle().await? {
                unloaded.push(CHATTERBOX_MODEL);
            }
        }
        Ok(UnloadedModels {
            unloaded,
            memory: self.memory_status().await,
        })
    }

    /// Trims idle memory; the bundled models keep none that can be trimmed.
    pub(crate) async fn trim_idle_models(&self) -> TrimmedModels {
        TrimmedModels {
            trimmed: [],
            memory: self.memory_status().await,
        }
    }

    /// Trims one model's idle memory.
    ///
    /// Bundled models keep their weights resident, so a loaded model cannot be
    /// trimmed and an unloaded one has nothing to trim. A name the catalog does
    /// not hold is a missing model.
    pub(crate) fn trim_model(
        &self,
        name: &str,
    ) -> Result<crate::models::Completed, crate::speech::Error> {
        let model = self
            .bundled_model(name)
            .ok_or(crate::speech::Error::ModelSelection(
                crate::models::SelectionError::Missing,
            ))?;
        let resident = model.name.rsplit_once(':').is_some_and(|(family, tag)| {
            self.loaded_models()
                .models
                .iter()
                .any(|model| model.name == family && model.tag == tag)
        });
        if resident {
            return Err(crate::speech::Error::Invalid(
                "This model cannot trim memory without unloading its weights",
            ));
        }
        Ok(crate::models::Completed)
    }
}
