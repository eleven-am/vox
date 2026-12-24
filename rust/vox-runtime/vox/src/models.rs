//! The models bundled with the server: their names, descriptions and
//! assets, and how requests select them.

mod alias;
mod bundled;
mod catalog;
mod completed;
mod selection;

pub(crate) use bundled::{Model, ModelDetail};
pub(crate) use catalog::Catalog;
pub(crate) use completed::Completed;
pub(crate) use selection::{Kind, SelectionError};

use crate::Vox;

impl Vox {
    /// The canonical name of the requested model of `kind`; an empty name
    /// selects the default and stays empty.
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

    /// The description of bundled model `name`, if there is one.
    pub(crate) fn bundled_model(&self, name: &str) -> Option<Model> {
        self.catalog.find(name).map(|model| model.info)
    }

    /// The detail of bundled model `name`, if there is one.
    pub(crate) fn model_detail<'a>(&'a self, name: &'a str) -> Option<ModelDetail<'a>> {
        self.catalog.find(name).map(|model| model.detail(name))
    }

    /// Every bundled model's description.
    pub(crate) fn models(&self) -> impl Iterator<Item = Model> + '_ {
        self.catalog.models()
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
