//! The AudioSet ontology's parent-child graph, resolved into the ancestors of
//! every class.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde::Deserialize;

use crate::speech_context::model_error::ModelError;

#[derive(Deserialize)]
struct Item {
    id: String,
    child_ids: Vec<String>,
}

/// The ancestor IDs of every ontology class, root first, nearest parent last.
pub(super) struct Ancestors {
    by_id: HashMap<String, Vec<String>>,
}

impl Ancestors {
    /// Resolves the ancestors from the ontology's JSON, failing on an empty or
    /// duplicate ID, a repeated or unknown child, or a cycle.
    ///
    /// A class's ancestors are, for each parent in sorted order, the parent's
    /// own ancestors followed by the parent, without repeats.
    pub(super) fn parse(json: &str) -> Result<Self, ModelError> {
        let items: Vec<Item> = serde_json::from_str(json)
            .map_err(|error| ModelError::Invalid(format!("AudioSet ontology: {error}")))?;
        let parents = parents_by_id(&items)?;
        let mut by_id = HashMap::new();
        let mut visiting = HashSet::new();
        for item in &items {
            collect(&item.id, &parents, &mut by_id, &mut visiting)?;
        }
        Ok(Self { by_id })
    }

    /// The ancestors of `id`, or `None` when the ontology has no such class.
    pub(super) fn of(&self, id: &str) -> Option<&[String]> {
        self.by_id.get(id).map(Vec::as_slice)
    }
}

fn parents_by_id(items: &[Item]) -> Result<HashMap<&str, BTreeSet<&str>>, ModelError> {
    let mut parents: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    for item in items {
        if item.id.is_empty() {
            return Err(invalid("an item has an empty id".into()));
        }
        if parents.insert(&item.id, BTreeSet::new()).is_some() {
            return Err(invalid(format!("duplicate id {}", item.id)));
        }
    }
    for item in items {
        if item.child_ids.iter().collect::<HashSet<_>>().len() != item.child_ids.len() {
            return Err(invalid(format!("item {} has duplicate child ids", item.id)));
        }
        for child in &item.child_ids {
            parents
                .get_mut(child.as_str())
                .ok_or_else(|| {
                    invalid(format!(
                        "child {child} referenced by {} is missing",
                        item.id
                    ))
                })?
                .insert(&item.id);
        }
    }
    Ok(parents)
}

fn collect<'a>(
    id: &'a str,
    parents: &HashMap<&'a str, BTreeSet<&'a str>>,
    resolved: &mut HashMap<String, Vec<String>>,
    visiting: &mut HashSet<&'a str>,
) -> Result<Vec<String>, ModelError> {
    if let Some(ancestors) = resolved.get(id) {
        return Ok(ancestors.clone());
    }
    if !visiting.insert(id) {
        return Err(invalid(format!("cycle at {id}")));
    }
    let mut ordered: Vec<String> = Vec::new();
    for &parent in &parents[id] {
        let parent_ancestors = collect(parent, parents, resolved, visiting)?;
        for ancestor in parent_ancestors.into_iter().chain([parent.to_owned()]) {
            if !ordered.contains(&ancestor) {
                ordered.push(ancestor);
            }
        }
    }
    visiting.remove(id);
    resolved.insert(id.to_owned(), ordered.clone());
    Ok(ordered)
}

fn invalid(reason: String) -> ModelError {
    ModelError::Invalid(format!("AudioSet ontology: {reason}"))
}
