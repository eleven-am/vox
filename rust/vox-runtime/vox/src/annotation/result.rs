//! An annotation of a text: its entities and topics, and the check that it
//! matches the text it annotates.

use serde::{Deserialize, Serialize};

/// The entities and topics the annotation model found in a text.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Annotation {
    /// The named entities, in text order.
    pub entities: Vec<Entity>,
    /// At most ten nonblank topics.
    pub topics: Vec<String>,
}

/// One named entity and the span of the text it covers.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Entity {
    /// The entity type, such as `PERSON` or `EMAIL`.
    #[serde(rename = "type")]
    pub kind: String,
    /// The entity's text, exactly as it appears in the source.
    pub text: String,
    /// The first character of the span, counted in Unicode scalar values.
    pub start_char: u32,
    /// The character after the span.
    pub end_char: u32,
}

impl From<Entity> for crate::grpc::wire::Entity {
    fn from(entity: Entity) -> Self {
        Self {
            r#type: entity.kind,
            text: entity.text,
            start_char: entity.start_char,
            end_char: entity.end_char,
        }
    }
}

impl From<crate::grpc::wire::Entity> for Entity {
    fn from(entity: crate::grpc::wire::Entity) -> Self {
        Self {
            kind: entity.r#type,
            text: entity.text,
            start_char: entity.start_char,
            end_char: entity.end_char,
        }
    }
}

impl Annotation {
    /// Whether the annotation is one the model may return for `text`: at
    /// most ten nonblank topics, and entities whose spans match `text`.
    pub(super) fn valid(&self, text: &str) -> bool {
        if self.topics.len() > 10 || self.topics.iter().any(|topic| topic.is_empty()) {
            return false;
        }
        if self.entities.is_empty() {
            return true;
        }
        let boundaries: Vec<_> = text
            .char_indices()
            .map(|(index, _)| index)
            .chain([text.len()])
            .collect();
        self.entities.iter().all(|entity| {
            !entity.kind.is_empty()
                && !entity.text.is_empty()
                && entity.start_char < entity.end_char
                && boundaries
                    .get(entity.start_char as usize)
                    .zip(boundaries.get(entity.end_char as usize))
                    .and_then(|(&start, &end)| text.get(start..end))
                    .is_some_and(|span| span == entity.text)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_indices_are_unicode_character_offsets() {
        let annotation: Annotation = serde_json::from_str(r#"{"entities":[{"type":"PERSON","text":"Zoë","start_char":2,"end_char":5}],"topics":[]}"#).unwrap();
        assert!(annotation.valid("é Zoë"));
        assert!(!annotation.valid("é Zo"));
        assert!(!annotation.valid("é Ana"));
    }
}
