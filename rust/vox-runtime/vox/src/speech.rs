use std::fs::File;

use serde::Serialize;
use vox_tts::Synthesis;

use crate::Vox;

pub(crate) const PARAKEET_MODEL: &str = "parakeet-stt:tdt-0.6b-v3";
const MAX_TRANSCRIPT_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
pub(crate) enum Error {
    Invalid(&'static str),
    Busy,
    Unavailable,
    Internal,
}

pub(crate) struct RecordingRequest {
    pub file: File,
    pub model: String,
}

#[derive(Serialize)]
pub(crate) struct Transcript {
    pub text: String,
}

pub(crate) struct SpeechRequest {
    pub input: String,
    pub model: String,
    pub voice: String,
    pub speed: f32,
    pub language: String,
}

impl Vox {
    pub(crate) async fn transcribe_audio(
        &self,
        request: RecordingRequest,
    ) -> Result<Transcript, Error> {
        if !matches!(request.model.as_str(), "" | PARAKEET_MODEL) {
            return Err(Error::Invalid("Unsupported transcription model"));
        }
        let mut text = String::new();
        let mut transcript_limit = false;
        let result = self
            .stt
            .transcribe_recording(request.file, |segment| {
                let segment = segment.text.trim();
                if segment.is_empty() {
                    return Ok(());
                }
                if text.len().saturating_add(segment.len()).saturating_add(1) > MAX_TRANSCRIPT_BYTES
                {
                    transcript_limit = true;
                    return Err(vox_stt::Error::Cancelled);
                }
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(segment);
                Ok(())
            })
            .await;
        if transcript_limit {
            return Err(Error::Invalid("Transcription exceeds the response limit"));
        }
        result.map_err(Error::from)?;
        Ok(Transcript { text })
    }

    pub(crate) async fn generate_speech(&self, req: SpeechRequest) -> Result<Synthesis, Error> {
        if req.input.trim().is_empty() {
            return Err(Error::Invalid("Speech input must be nonempty"));
        }
        self.tts
            .from_article(&req.model, &req.voice, &req.language, req.speed, req.input)
            .await
            .map_err(Error::from)
    }
}

impl From<vox_stt::Error> for Error {
    fn from(error: vox_stt::Error) -> Self {
        match error {
            vox_stt::Error::InvalidAudio(reason) => Self::Invalid(reason),
            vox_stt::Error::RecordingDecode(error)
                if error.kind() == std::io::ErrorKind::InvalidData =>
            {
                Self::Invalid("Unable to decode the uploaded audio")
            }
            vox_stt::Error::Busy => Self::Busy,
            vox_stt::Error::Closed
            | vox_stt::Error::Model(_)
            | vox_stt::Error::WorkerInterrupted(_) => Self::Unavailable,
            _ => Self::Internal,
        }
    }
}

impl From<vox_tts::Error> for Error {
    fn from(error: vox_tts::Error) -> Self {
        match error {
            vox_tts::Error::Invalid(reason) | vox_tts::Error::Unsupported(reason) => {
                Self::Invalid(reason)
            }
            vox_tts::Error::Busy => Self::Busy,
            vox_tts::Error::Closed
            | vox_tts::Error::WorkerInterrupted(_)
            | vox_tts::Error::WorkerUnavailable(_)
            | vox_tts::Error::Model(_) => Self::Unavailable,
            vox_tts::Error::Cancelled => Self::Internal,
        }
    }
}
