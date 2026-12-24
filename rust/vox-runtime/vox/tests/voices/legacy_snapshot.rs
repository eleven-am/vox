//! A Python Vox voices directory imported into the voice store before the server starts.

use std::path::Path;

/// The imported voice and the reference recording it was saved with.
pub(crate) struct LegacyVoice {
    pub(crate) id: &'static str,
    pub(crate) reference: Vec<u8>,
}

/// Writes a Python voices snapshot holding one voice cloned from `reference`
/// under `private`, imports it into `storage` and asserts one voice arrived.
pub(crate) async fn import_legacy_voice(
    private: &Path,
    storage: &Path,
    reference: &Path,
) -> LegacyVoice {
    let snapshot = private.join("python-voices");
    let id = "a123b456";
    let source = snapshot.join(id);
    tokio::fs::create_dir_all(&source).await.unwrap();
    tokio::fs::write(
        source.join("metadata.json"),
        serde_json::to_vec(&serde_json::json!({
            "id": id, "name": "Imported voice", "language": "en-gb", "gender": "female",
            "description": "Custom cloned voice", "created_at": 1760000000
        }))
        .unwrap(),
    )
    .await
    .unwrap();
    let reference = tokio::fs::read(reference).await.unwrap();
    tokio::fs::write(source.join("reference.wav"), &reference)
        .await
        .unwrap();
    assert_eq!(
        vox::import_python_voices(&snapshot, storage).await.unwrap(),
        1
    );
    LegacyVoice { id, reference }
}
