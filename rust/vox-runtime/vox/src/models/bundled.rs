//! A bundled model's description and the asset files it is served from.

use std::{collections::BTreeMap, io, path::Path};

use serde::Serialize;
use vox_runtime::cuda::model_assets::manifest_assets;

use super::Kind;

/// A bundled model as the model listings describe it.
#[derive(Clone, Copy, Serialize)]
pub(crate) struct Model {
    /// The canonical model name.
    pub name: &'static str,
    /// Whether the model recognizes or synthesizes speech.
    #[serde(rename = "type")]
    pub kind: Kind,
    /// The weight format.
    pub format: &'static str,
    /// The model architecture.
    pub architecture: &'static str,
    /// Total size of the model's assets.
    pub size_bytes: u64,
    /// A short description.
    pub description: &'static str,
}

/// One asset file of a bundled model, as a model detail layer.
#[derive(Serialize)]
pub(crate) struct ModelLayer {
    /// `application/vox.model.<extension>`.
    pub media_type: String,
    /// `sha256-<hex>` of the asset.
    pub digest: String,
    /// The asset's size in bytes.
    pub size: u64,
    /// The asset's file name.
    pub filename: &'static str,
}

/// The detail of one model, answering a show request.
#[derive(Serialize)]
pub(crate) struct ModelDetail<'a> {
    /// The name the client asked for.
    pub name: &'a str,
    /// Architecture, kind, format, description and device.
    pub config: BTreeMap<&'static str, &'static str>,
    /// The model's asset files.
    pub layers: &'a [ModelLayer],
}

/// A model bundled with the server: its description and its asset files.
pub(super) struct BundledModel {
    /// What the model is and how large it is.
    pub(super) info: Model,
    /// The model's asset files.
    pub(super) layers: Vec<ModelLayer>,
}

impl BundledModel {
    /// Describes the model whose assets `manifest` lists under `directory`.
    /// Fails when an asset is missing or the sizes overflow.
    pub(super) fn from_assets(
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

    /// The model's detail, named as `requested`.
    pub(super) fn detail<'a>(&'a self, requested: &'a str) -> ModelDetail<'a> {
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
