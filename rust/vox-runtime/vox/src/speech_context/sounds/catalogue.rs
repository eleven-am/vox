//! The sound classes a tagging model scores: its label file joined with the
//! AudioSet ontology.

use std::path::Path;

use serde::Deserialize;

use super::{ontology::Ancestors, CATALOGUE_FILE, ONTOLOGY_FILE};
use crate::speech_context::{
    model_error::{require_file, ModelError},
    observations::SoundClass,
};

#[derive(Deserialize)]
struct Row {
    index: usize,
    mid: String,
    display_name: String,
}

/// Reads the class catalogue from `directory`: every class of the label file
/// in index order, each with its ontology ancestors.
pub(super) fn load(directory: &Path) -> Result<Vec<SoundClass>, ModelError> {
    let labels = read(&require_file(directory, CATALOGUE_FILE)?)?;
    let ontology = read(&require_file(directory, ONTOLOGY_FILE)?)?;
    build(&labels, &ontology)
}

/// Joins the label file `labels_csv` (`index,mid,display_name` rows numbered
/// from zero) with the ontology JSON, failing when a class is missing from
/// the ontology or the indices are not consecutive.
pub(super) fn build(labels_csv: &str, ontology_json: &str) -> Result<Vec<SoundClass>, ModelError> {
    let ancestors = Ancestors::parse(ontology_json)?;
    let mut classes = Vec::new();
    for row in csv::Reader::from_reader(labels_csv.as_bytes()).deserialize() {
        let row: Row =
            row.map_err(|error| ModelError::Invalid(format!("class labels: {error}")))?;
        if row.index != classes.len() {
            return Err(ModelError::Invalid(format!(
                "class label index {} follows {} classes",
                row.index,
                classes.len()
            )));
        }
        let class_ancestors = ancestors.of(&row.mid).ok_or_else(|| {
            ModelError::Invalid(format!(
                "class {} is missing from the AudioSet ontology",
                row.mid
            ))
        })?;
        classes.push(SoundClass {
            id: row.mid,
            label: row.display_name,
            ancestor_ids: class_ancestors.to_vec(),
        });
    }
    if classes.is_empty() {
        return Err(ModelError::Invalid("class labels are empty".into()));
    }
    Ok(classes)
}

fn read(path: &Path) -> Result<String, ModelError> {
    std::fs::read_to_string(path)
        .map_err(|error| ModelError::Invalid(format!("{}: {error}", path.display())))
}
