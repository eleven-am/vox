use serde::Serialize;

use crate::{speech::PARAKEET_MODEL, Vox};
use vox_runtime::cuda::{headroom, status_kib, ResidentWorker};
use vox_tts::{CHATTERBOX_MODEL, KOKORO_MODEL};

#[derive(Serialize)]
pub(crate) struct Health {
    pub status: &'static str,
}

pub(crate) fn health() -> Health {
    Health { status: "ok" }
}

#[derive(Serialize)]
pub(crate) struct LoadedModels {
    pub models: Vec<LoadedModel>,
}

#[derive(Serialize)]
pub(crate) struct LoadedModel {
    pub name: &'static str,
    pub tag: &'static str,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub device: &'static str,
    pub vram_bytes: Option<u64>,
    pub loaded_at: f64,
    pub last_used: f64,
    pub ref_count: usize,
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
    pub(crate) fn loaded_models(&self) -> LoadedModels {
        LoadedModels {
            models: self
                .resident_models(false)
                .map(|memory| memory.model)
                .collect(),
        }
    }

    fn resident_models(&self, include_rss: bool) -> impl Iterator<Item = ModelMemory> {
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

    pub(crate) async fn memory_status(&self) -> MemoryStatus {
        let device = match self.memory_probe.try_lock() {
            Ok(_probe) => headroom::device_memory(self.cuda_device).await.ok(),
            Err(_) => None,
        };
        let models: Vec<_> = self.resident_models(true).collect();
        let active_model_count = models
            .iter()
            .filter(|memory| memory.model.ref_count > 0)
            .count();
        MemoryStatus {
            device: DeviceMemory {
                device: "cuda",
                free_bytes: device.as_ref().map(|device| device.free_bytes),
                total_bytes: device.map(|device| device.total_bytes),
                torch_allocated_bytes: None,
                torch_reserved_bytes: None,
            },
            process: ProcessMemory::snapshot(),
            idle_trim_seconds: 0,
            estimated_loaded_vram_bytes: None,
            active_model_count,
            models,
        }
    }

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
    pub(crate) fn trim_model(&self, name: &str) -> Result<TrimmedModel, crate::speech::Error> {
        self.bundled_model(name)
            .ok_or(crate::speech::Error::ModelSelection(
                crate::models::SelectionError::Missing,
            ))?;
        let name = crate::models::canonical_name(name);
        let resident = name.rsplit_once(':').is_some_and(|(family, tag)| {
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
        Ok(TrimmedModel { status: "success" })
    }
}

#[derive(Serialize)]
pub(crate) struct TrimmedModel {
    status: &'static str,
}

#[derive(Serialize)]
pub(crate) struct TrimmedModels {
    trimmed: [&'static str; 0],
    memory: MemoryStatus,
}

#[derive(Serialize)]
pub(crate) struct UnloadedModels {
    unloaded: Vec<&'static str>,
    memory: MemoryStatus,
}

#[derive(Serialize)]
pub(crate) struct MemoryStatus {
    device: DeviceMemory,
    process: ProcessMemory,
    idle_trim_seconds: u64,
    estimated_loaded_vram_bytes: Option<u64>,
    active_model_count: usize,
    models: Vec<ModelMemory>,
}

#[derive(Serialize)]
struct ModelMemory {
    #[serde(flatten)]
    model: LoadedModel,
    is_evictable: bool,
    is_trimmable: bool,
    backend_memory: BackendMemory,
}

#[derive(Serialize)]
struct BackendMemory {
    rss_bytes: Option<u64>,
    peak_rss_bytes: Option<u64>,
}

#[derive(Serialize)]
struct DeviceMemory {
    device: &'static str,
    free_bytes: Option<u64>,
    total_bytes: Option<u64>,
    torch_allocated_bytes: Option<u64>,
    torch_reserved_bytes: Option<u64>,
}

#[derive(Serialize)]
struct ProcessMemory {
    rss_bytes: Option<u64>,
    peak_rss_bytes: Option<u64>,
    cgroup_current_bytes: Option<u64>,
    cgroup_peak_bytes: Option<u64>,
    cgroup_limit_bytes: Option<u64>,
}

impl ProcessMemory {
    fn snapshot() -> Self {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let read = |file: &str| std::fs::read_to_string(file).ok()?.trim().parse().ok();
        Self {
            rss_bytes: status_kib(&status, "VmRSS:"),
            peak_rss_bytes: status_kib(&status, "VmHWM:"),
            cgroup_current_bytes: read("/sys/fs/cgroup/memory.current"),
            cgroup_peak_bytes: read("/sys/fs/cgroup/memory.peak"),
            cgroup_limit_bytes: read("/sys/fs/cgroup/memory.max"),
        }
    }
}

#[derive(Serialize)]
pub(crate) struct Readiness {
    status: &'static str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unhealthy_models: Vec<&'static str>,
}

impl Readiness {
    pub fn from_engines(recognition: bool, default_synthesis: bool) -> Self {
        let unhealthy_models = [
            (PARAKEET_MODEL, recognition),
            (KOKORO_MODEL, default_synthesis),
        ]
        .into_iter()
        .filter_map(|(model, ready)| (!ready).then_some(model))
        .collect::<Vec<_>>();
        let status = if unhealthy_models.is_empty() {
            "ok"
        } else {
            "unavailable"
        };
        Self {
            status,
            unhealthy_models,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, to_value};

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

    #[test]
    fn probes_use_python_payloads_and_omit_empty_unhealthy_models() {
        assert_eq!(to_value(health()).unwrap(), json!({"status":"ok"}));
        assert_eq!(
            to_value(Readiness::from_engines(true, true)).unwrap(),
            json!({"status":"ok"})
        );
        assert_eq!(
            to_value(Readiness::from_engines(false, true)).unwrap(),
            json!({"status":"unavailable","unhealthy_models":[PARAKEET_MODEL]})
        );
        assert_eq!(
            to_value(Readiness::from_engines(true, false)).unwrap(),
            json!({"status":"unavailable","unhealthy_models":[KOKORO_MODEL]})
        );
    }
}
