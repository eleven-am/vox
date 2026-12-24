use std::{collections::BTreeMap, io, path::Path};

use serde::Serialize;
use vox_runtime::cuda::model_assets::{
    manifest_assets, CHATTERBOX_MANIFEST, KOKORO_MANIFEST, PARAKEET_MANIFEST,
};

use crate::{speech, Vox};

pub(crate) fn canonical_name(name: &str) -> &str {
    match name {
        "parakeet" | "parakeet-stt" | "parakeet:tdt-0.6b-v3" | "parakeet-stt-onnx:tdt-0.6b-v3" => {
            speech::PARAKEET_MODEL
        }
        "kokoro" | "kokoro-tts" | "kokoro:v1.0" | "kokoro-tts-onnx:v1.0" => vox_tts::KOKORO_MODEL,
        "chatterbox" | "chatterbox-tts" | "chatterbox-tts-turbo" | "chatterbox:0.1.7" => {
            vox_tts::CHATTERBOX_MODEL
        }
        name => name,
    }
}

#[derive(Clone, Copy, Serialize)]
pub(crate) struct Model {
    pub name: &'static str,
    #[serde(rename = "type")]
    pub kind: Kind,
    pub format: &'static str,
    pub architecture: &'static str,
    pub size_bytes: u64,
    pub description: &'static str,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Kind {
    Stt,
    Tts,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stt => "stt",
            Self::Tts => "tts",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SelectionError {
    Missing,
    WrongKind(Kind),
}

impl SelectionError {
    pub fn message(self) -> &'static str {
        match self {
            Self::Missing => "Model is not installed",
            Self::WrongKind(Kind::Stt) => "Requested model is not an STT model",
            Self::WrongKind(Kind::Tts) => "Requested model is not a TTS model",
        }
    }
}

#[derive(Serialize)]
pub(crate) struct ModelLayer {
    pub media_type: String,
    pub digest: String,
    pub size: u64,
    pub filename: &'static str,
}

#[derive(Serialize)]
pub(crate) struct ModelDetail<'a> {
    pub name: &'a str,
    pub config: BTreeMap<&'static str, &'static str>,
    pub layers: &'a [ModelLayer],
}

struct BundledModel {
    info: Model,
    layers: Vec<ModelLayer>,
}

impl BundledModel {
    fn from_assets(
        name: &'static str,
        kind: Kind,
        architecture: &'static str,
        description: &'static str,
        directory: &Path,
        manifest: &'static str,
    ) -> io::Result<Self> {
        let layers = manifest_assets(manifest)
            .map(|asset| {
                let filename = asset.filename();
                let size = asset.size(directory).map_err(|error| {
                    io::Error::new(error.kind(), format!("{name} / {filename}: {error}"))
                })?;
                let extension = filename
                    .rsplit_once('.')
                    .map_or("bin", |(_, extension)| extension);
                Ok(ModelLayer {
                    media_type: format!("application/vox.model.{extension}"),
                    digest: format!("sha256-{}", asset.sha256()),
                    size,
                    filename,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let size_bytes = layers.iter().try_fold(0_u64, |total, layer| {
            total
                .checked_add(layer.size)
                .ok_or_else(|| io::Error::other("model asset sizes overflow"))
        })?;
        let info = Model {
            name,
            kind,
            format: "onnx",
            architecture,
            size_bytes,
            description,
        };
        Ok(Self { info, layers })
    }

    fn detail<'a>(&'a self, requested: &'a str) -> ModelDetail<'a> {
        ModelDetail {
            name: requested,
            config: BTreeMap::from([
                ("architecture", self.info.architecture),
                ("type", self.info.kind.as_str()),
                ("format", self.info.format),
                ("description", self.info.description),
                ("device", "cuda"),
            ]),
            layers: &self.layers,
        }
    }
}

pub(crate) struct Catalog(Vec<BundledModel>);

impl Catalog {
    pub fn from_configuration(
        parakeet: &Path,
        kokoro: &Path,
        chatterbox: Option<&Path>,
    ) -> io::Result<Self> {
        let mut models = vec![
            BundledModel::from_assets(
                speech::PARAKEET_MODEL,
                Kind::Stt,
                "parakeet-tdt",
                "CUDA transcription",
                parakeet,
                PARAKEET_MANIFEST,
            )?,
            BundledModel::from_assets(
                vox_tts::KOKORO_MODEL,
                Kind::Tts,
                "kokoro-tts",
                "CUDA synthesis with preset voices",
                kokoro,
                KOKORO_MANIFEST,
            )?,
        ];
        if let Some(directory) = chatterbox {
            models.push(BundledModel::from_assets(
                vox_tts::CHATTERBOX_MODEL,
                Kind::Tts,
                "chatterbox-tts-turbo",
                "CUDA synthesis with reference voices",
                directory,
                CHATTERBOX_MANIFEST,
            )?);
        }
        Ok(Self(models))
    }

    /// Answers a pull request for `name`.
    ///
    /// Models are bundled with the server, so pulling a bundled model reports
    /// success at once, as Python Vox does for a model already present. A name
    /// the catalog does not hold is [`SelectionError::Missing`].
    fn pull_status(&self, name: &str) -> Result<Completed, SelectionError> {
        self.find(name).ok_or(SelectionError::Missing)?;
        Ok(Completed)
    }

    fn find(&self, name: &str) -> Option<&BundledModel> {
        let name = canonical_name(name);
        self.0.iter().find(|model| model.info.name == name)
    }

    fn select(&self, name: &str, kind: Kind) -> Result<&'static str, SelectionError> {
        let model = self.find(name).ok_or(SelectionError::Missing)?;
        if model.info.kind != kind {
            return Err(SelectionError::WrongKind(kind));
        }
        Ok(model.info.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_catalog_lists_only_worker_assets_and_reports_their_sizes() {
        let directory = tempfile::tempdir().unwrap();
        let parakeet = directory.path().join("parakeet");
        let kokoro = directory.path().join("kokoro");
        let chatterbox = directory.path().join("chatterbox");
        for (root, manifest) in [
            (&parakeet, PARAKEET_MANIFEST),
            (&kokoro, KOKORO_MANIFEST),
            (&chatterbox, CHATTERBOX_MANIFEST),
        ] {
            for (index, asset) in manifest_assets(manifest).enumerate() {
                let path = root.join(asset.filename());
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, vec![1; index + 1]).unwrap();
            }
        }
        std::fs::write(parakeet.join("source.wav"), [1; 100]).unwrap();
        let catalog = Catalog::from_configuration(&parakeet, &kokoro, Some(&chatterbox)).unwrap();
        let model = catalog.find("parakeet").unwrap();
        assert_eq!(model.info.size_bytes, 10);
        assert_eq!(model.layers.len(), 4);
        let layer = &model.layers[0];
        assert_eq!(layer.filename, "encoder.onnx");
        assert_eq!(layer.media_type, "application/vox.model.onnx");
        assert_eq!(
            layer.digest,
            format!(
                "sha256-{}",
                manifest_assets(PARAKEET_MANIFEST).next().unwrap().sha256()
            )
        );
        assert_eq!(layer.size, 1);
        let detail = serde_json::to_value(model.detail("parakeet")).unwrap();
        assert_eq!(detail["name"], "parakeet");
        assert_eq!(detail["config"]["type"], "stt");
        assert_eq!(detail["config"]["device"], "cuda");
        assert_eq!(detail["layers"].as_array().unwrap().len(), 4);
        assert_eq!(catalog.find("kokoro").unwrap().info.size_bytes, 6);
        assert_eq!(
            catalog.select("parakeet", Kind::Stt),
            Ok(speech::PARAKEET_MODEL)
        );
        assert_eq!(
            catalog.select("kokoro:v2", Kind::Tts),
            Err(SelectionError::Missing)
        );
        assert_eq!(
            catalog.select("kokoro", Kind::Stt),
            Err(SelectionError::WrongKind(Kind::Stt))
        );
        assert_eq!(
            catalog.select(speech::PARAKEET_MODEL, Kind::Tts),
            Err(SelectionError::WrongKind(Kind::Tts))
        );
        assert_eq!(
            serde_json::to_value(catalog.pull_status("kokoro").unwrap()).unwrap(),
            serde_json::json!({"status": "success"})
        );
        assert_eq!(
            catalog.pull_status("whisper").err(),
            Some(SelectionError::Missing)
        );
        let clone_model = catalog.find("chatterbox").unwrap();
        assert_eq!(clone_model.layers.len(), 9);
        assert_eq!(clone_model.info.size_bytes, 45);
        assert!(Catalog::from_configuration(&parakeet, &kokoro, None)
            .unwrap()
            .find("chatterbox")
            .is_none());
        std::fs::remove_file(kokoro.join("voices.bin")).unwrap();
        assert!(
            matches!(Catalog::from_configuration(&parakeet, &kokoro, None), Err(error) if error.kind() == io::ErrorKind::NotFound)
        );
    }

    #[test]
    fn bundled_model_aliases_do_not_substitute_other_versions() {
        assert_eq!(
            canonical_name("parakeet:tdt-0.6b-v3"),
            speech::PARAKEET_MODEL
        );
        assert_eq!(canonical_name("kokoro"), vox_tts::KOKORO_MODEL);
        assert_eq!(
            canonical_name("chatterbox:0.1.7"),
            vox_tts::CHATTERBOX_MODEL
        );
        for unavailable in [
            "parakeet:tdt-1.1b",
            "parakeet:tdt-0.6b",
            "kokoro:v2",
            "chatterbox-multilingual",
        ] {
            assert_eq!(canonical_name(unavailable), unavailable);
        }
    }
}

impl Vox {
    pub(crate) fn select_requested_model(
        &self,
        name: &str,
        kind: Kind,
    ) -> Result<&'static str, SelectionError> {
        if name.is_empty() {
            Ok("")
        } else {
            self.catalog.select(name, kind)
        }
    }

    pub(crate) fn bundled_model(&self, name: &str) -> Option<Model> {
        self.catalog.find(name).map(|model| model.info)
    }

    pub(crate) fn model_detail<'a>(&'a self, name: &'a str) -> Option<ModelDetail<'a>> {
        self.catalog.find(name).map(|model| model.detail(name))
    }

    pub(crate) fn models(&self) -> impl Iterator<Item = Model> + '_ {
        self.catalog.0.iter().map(|model| model.info)
    }

    /// Answers a model pull from any transport; see [`Catalog::pull_status`].
    pub(crate) fn pull_status(&self, name: &str) -> Result<Completed, SelectionError> {
        self.catalog.pull_status(name)
    }

    /// Warms a bundled model at startup, as Python Vox's `--preload` does.
    ///
    /// Parakeet and Kokoro are always resident; Chatterbox starts loading in
    /// the background and then follows its idle policy. Fails with a message
    /// for a name that is not a bundled model.
    pub fn preload(&self, name: &str) -> Result<(), &'static str> {
        let model = self
            .bundled_model(name)
            .ok_or(SelectionError::Missing.message())?;
        if model.name == vox_tts::CHATTERBOX_MODEL {
            if let Some(chatterbox) = self.tts.chatterbox() {
                chatterbox.warm();
            }
        }
        Ok(())
    }
}

/// A model operation that finished at once, such as pulling or trimming a
/// bundled model; it serializes as `{"status":"success"}`.
pub(crate) struct Completed;

impl Completed {
    /// The status every completed operation reports.
    pub(crate) const STATUS: &'static str = "success";
}

impl Serialize for Completed {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut status = serializer.serialize_struct("Completed", 1)?;
        status.serialize_field("status", Self::STATUS)?;
        status.end()
    }
}
