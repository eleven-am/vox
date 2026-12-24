//! The models with a running worker and the memory each one holds.

use serde::Serialize;
use vox_runtime::cuda::ResidentWorker;
use vox_tts::{CHATTERBOX_MODEL, KOKORO_MODEL};

use crate::{speech::PARAKEET_MODEL, Vox};

/// The models with a running worker, as Python Vox's loaded listing.
#[derive(Serialize)]
pub(crate) struct LoadedModels {
    /// One entry per resident model.
    pub models: Vec<LoadedModel>,
}

/// One resident model.
#[derive(Serialize)]
pub(crate) struct LoadedModel {
    /// The model family.
    pub name: &'static str,
    /// The model version tag.
    pub tag: &'static str,
    /// `stt` or `tts`.
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// Always `cuda`.
    pub device: &'static str,
    /// Always `None`: the workers do not report their VRAM use.
    pub vram_bytes: Option<u64>,
    /// When the worker loaded, in Unix seconds.
    pub loaded_at: f64,
    /// When the worker last served a request, in Unix seconds.
    pub last_used: f64,
    /// Requests the model is serving now.
    pub ref_count: usize,
}

/// A resident model with its memory use and whether it can be freed.
#[derive(Serialize)]
pub(super) struct ModelMemory {
    /// The model and its load state.
    #[serde(flatten)]
    pub(super) model: LoadedModel,
    is_evictable: bool,
    is_trimmable: bool,
    backend_memory: BackendMemory,
}

#[derive(Serialize)]
struct BackendMemory {
    rss_bytes: Option<u64>,
    peak_rss_bytes: Option<u64>,
}

impl ModelMemory {
    fn new(
        model: &'static str,
        kind: &'static str,
        worker: ResidentWorker,
        requests: usize,
        can_unload: bool,
    ) -> Self {
        let (name, tag) = model.rsplit_once(':').expect("bundled model has a tag");
        Self {
            model: LoadedModel {
                name,
                tag,
                kind,
                device: "cuda",
                vram_bytes: None,
                loaded_at: worker.loaded_at,
                last_used: worker.last_used,
                ref_count: requests,
            },
            is_evictable: requests == 0 && can_unload,
            is_trimmable: false,
            backend_memory: BackendMemory {
                rss_bytes: worker.rss_bytes,
                peak_rss_bytes: worker.peak_rss_bytes,
            },
        }
    }
}

impl Vox {
    /// The models with a running worker.
    pub(crate) fn loaded_models(&self) -> LoadedModels {
        LoadedModels {
            models: self
                .resident_models(false)
                .map(|memory| memory.model)
                .collect(),
        }
    }

    /// Each model with a running worker, with its worker's memory when
    /// `include_rss` asks for it.
    pub(super) fn resident_models(&self, include_rss: bool) -> impl Iterator<Item = ModelMemory> {
        let stt = self.stt.load();
        let kokoro = self.kokoro();
        let kokoro_load = kokoro.load();
        let chatterbox = self.tts.chatterbox();
        [
            self.stt.resident_worker(include_rss).map(|worker| {
                ModelMemory::new(
                    PARAKEET_MODEL,
                    "stt",
                    worker,
                    stt.live_sessions + stt.recordings + stt.spoken_prefixes,
                    false,
                )
            }),
            kokoro.resident_worker(include_rss).map(|worker| {
                ModelMemory::new(
                    KOKORO_MODEL,
                    "tts",
                    worker,
                    kokoro_load.replies + kokoro_load.articles,
                    false,
                )
            }),
            chatterbox.and_then(|engine| {
                let load = engine.load();
                engine.resident_worker(include_rss).map(|worker| {
                    ModelMemory::new(
                        CHATTERBOX_MODEL,
                        "tts",
                        worker,
                        load.replies + load.articles,
                        true,
                    )
                })
            }),
        ]
        .into_iter()
        .flatten()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, to_value};

    use super::*;

    #[test]
    fn loaded_summary_does_not_substitute_disk_size_for_unknown_vram() {
        let worker = ResidentWorker {
            loaded_at: 1700000000.0,
            last_used: 1700000001.0,
            rss_bytes: Some(4096),
            peak_rss_bytes: Some(8192),
        };
        let memory = ModelMemory::new(KOKORO_MODEL, "tts", worker, 2, false);
        assert_eq!(
            to_value(&memory).unwrap()["backend_memory"],
            json!({"rss_bytes":4096, "peak_rss_bytes":8192})
        );
        assert_eq!(
            to_value(memory.model).unwrap(),
            json!({"name":"kokoro-tts", "tag":"v1.0", "type":"tts", "device":"cuda",
                "vram_bytes":null, "loaded_at":1700000000.0, "last_used":1700000001.0, "ref_count":2})
        );
    }
}
