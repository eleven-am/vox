//! The answer to a model operation that needs no work.

use serde::Serialize;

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
