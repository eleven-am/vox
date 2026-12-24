//! Entity and topic annotation of transcripts by the Python annotation
//! model.

mod analyzer;
mod bridge;
mod result;

pub(crate) use analyzer::Analyzer;
pub(crate) use result::{Annotation, Entity};
