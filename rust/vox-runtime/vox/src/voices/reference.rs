//! An uploaded voice recording turned into what the store keeps: the source
//! WAV and, when it differs, the prepared excerpt Chatterbox speaks from.

use std::{io, sync::Arc, time::Duration};

use tokio::sync::Semaphore;
use vox_stt::SAMPLE_RATE;

use super::{preparation, Error, MAX_SOURCE_BYTES};

/// A voice recording ready to store.
pub(super) struct VoiceReference {
    /// The recording as a WAV file: the upload itself when it was a WAV,
    /// otherwise the decoded audio at the recognizer's sample rate.
    pub(super) source: Vec<u8>,
    /// The prepared excerpt, or `None` when it equals `source`.
    pub(super) prepared: Option<Vec<u8>>,
}

impl VoiceReference {
    /// Checks and prepares `audio`, holding one of `decoders` while it runs.
    ///
    /// A WAV upload is prepared directly; anything else is decoded first, for
    /// at most 15 seconds. Fails with [`Error::Invalid`] for unusable audio
    /// and [`Error::Busy`] when no decoder is free.
    pub(super) async fn prepare(audio: Vec<u8>, decoders: &Arc<Semaphore>) -> Result<Self, Error> {
        if audio.is_empty() || audio.len() > MAX_SOURCE_BYTES {
            return Err(Error::Invalid(
                "Voice audio must be nonempty and at most 8 MiB",
            ));
        }
        let slot = Arc::new(
            decoders
                .clone()
                .try_acquire_owned()
                .map_err(|_| Error::Busy)?,
        );
        if audio.starts_with(b"RIFF") && audio.get(8..12) == Some(b"WAVE") {
            return tokio::task::spawn_blocking(move || {
                let _slot = slot;
                let prepared = preparation::prepare_reference(&vox_stt::complete_wav_sizes(&audio))
                    .map_err(invalid_reference)?;
                let prepared = (prepared != audio).then_some(prepared);
                Ok(Self {
                    source: audio,
                    prepared,
                })
            })
            .await
            .map_err(|_| Error::Unavailable)?;
        }
        let samples = tokio::time::timeout(
            Duration::from_secs(15),
            vox_stt::decode_audio_chunk(
                &audio,
                slot.clone(),
                None,
                SAMPLE_RATE as usize * preparation::MAX_SOURCE_SECONDS as usize,
            ),
        )
        .await
        .map_err(|_| Error::Unavailable)?
        .map_err(|error| match error {
            vox_stt::Error::InvalidAudio(_) => {
                Error::Invalid("Expected a supported voice reference of 1–30 seconds")
            }
            vox_stt::Error::RecordingDecode(error)
                if error.kind() == io::ErrorKind::InvalidData =>
            {
                Error::Invalid("Expected a supported voice reference of 1–30 seconds")
            }
            _ => Error::Unavailable,
        })?;
        drop(audio);
        tokio::task::spawn_blocking(move || {
            let _slot = slot;
            let prepared =
                preparation::prepare_samples(&samples, SAMPLE_RATE).map_err(invalid_reference)?;
            let source =
                preparation::encode_wave(&samples, SAMPLE_RATE).map_err(invalid_reference)?;
            let prepared = (prepared != source).then_some(prepared);
            Ok(Self { source, prepared })
        })
        .await
        .map_err(|_| Error::Unavailable)?
    }

    /// Bytes this reference takes in the store.
    pub(super) fn len(&self) -> u64 {
        (self.source.len() + self.prepared.as_ref().map_or(0, Vec::len)) as u64
    }
}

fn invalid_reference(_: io::Error) -> Error {
    Error::Invalid("Expected 1–30 seconds of clear, audible reference audio without heavy clipping")
}
