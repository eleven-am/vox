//! The catalog of bundled models: finding, selecting and pulling them.

use std::{io, path::Path};

use vox_runtime::cuda::model_assets::{CHATTERBOX_MANIFEST, KOKORO_MANIFEST, PARAKEET_MANIFEST};

use super::{alias::canonical_name, bundled::BundledModel, Completed, Kind, Model, SelectionError};
use crate::speech;

/// The models this server bundles.
pub(crate) struct Catalog(Vec<BundledModel>);

impl Catalog {
    /// The Parakeet and Kokoro models, and Chatterbox when its directory is
    /// given, described from their asset directories. Fails when an asset is
    /// missing.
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
    pub(super) fn pull_status(&self, name: &str) -> Result<Completed, SelectionError> {
        self.find(name).ok_or(SelectionError::Missing)?;
        Ok(Completed)
    }

    /// The bundled model `name` or one of its aliases names.
    pub(super) fn find(&self, name: &str) -> Option<&BundledModel> {
        let name = canonical_name(name);
        self.0.iter().find(|model| model.info.name == name)
    }

    /// The canonical name of model `name`, which must be of `kind`.
    pub(super) fn select(&self, name: &str, kind: Kind) -> Result<&'static str, SelectionError> {
        let model = self.find(name).ok_or(SelectionError::Missing)?;
        if model.info.kind != kind {
            return Err(SelectionError::WrongKind(kind));
        }
        Ok(model.info.name)
    }

    /// Every bundled model's description.
    pub(super) fn models(&self) -> impl Iterator<Item = Model> + '_ {
        self.0.iter().map(|model| model.info)
    }
}

#[cfg(test)]
mod tests {
    use vox_runtime::cuda::model_assets::manifest_assets;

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
}
