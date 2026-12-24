//! The gRPC `TranscriptionService`: inline recordings transcribed with
//! Parakeet, and text annotation, both behind [`TranscriptionAdmission`].

use std::{io::Write, sync::Arc};

use tonic::service::interceptor::InterceptedService;
use tonic::{Request, Response, Status};

use super::admission::{admitted, AdmittedRequest, TranscriptionAdmission};
use crate::{
    grpc::{
        status::speech_status,
        wire::{
            self,
            transcription_service_server::{TranscriptionService, TranscriptionServiceServer},
        },
    },
    speech, Vox,
};

const MAX_INLINE_RECORDING_BYTES: usize = 64 * 1024 * 1024;
const RECORDING_ENVELOPE_BYTES: usize = 64 * 1024;

/// The transcription service, requiring `key` when set and accepting
/// recordings of at most `upload_bytes`, capped at 64 MiB.
pub(in crate::grpc) fn transcription_service(
    vox: Arc<Vox>,
    key: Option<String>,
    upload_bytes: usize,
) -> InterceptedService<TranscriptionServiceServer<Transcription>, TranscriptionAdmission> {
    let bytes = inline_recording_limit(upload_bytes);
    let service = TranscriptionServiceServer::new(Transcription { vox, bytes })
        .max_decoding_message_size(bytes + RECORDING_ENVELOPE_BYTES);
    InterceptedService::new(service, TranscriptionAdmission::new(key))
}

fn inline_recording_limit(upload_bytes: usize) -> usize {
    upload_bytes.min(MAX_INLINE_RECORDING_BYTES)
}

/// Transcribes admitted recordings of at most `bytes` and annotates text.
pub(in crate::grpc) struct Transcription {
    vox: Arc<Vox>,
    bytes: usize,
}

async fn stage_recording(audio: Vec<u8>, slot: AdmittedRequest) -> Result<std::fs::File, Status> {
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let mut file = tempfile::tempfile()?;
        file.write_all(&audio)?;
        file.flush()?;
        Ok::<_, std::io::Error>(file)
    })
    .await
    .map_err(|_| Status::internal("Could not stage recording"))?
    .map_err(|_| Status::internal("Could not stage recording"))
}

#[tonic::async_trait]
impl TranscriptionService for Transcription {
    async fn transcribe(
        &self,
        mut request: Request<wire::TranscribeRequest>,
    ) -> Result<Response<wire::TranscribeResponse>, Status> {
        let slot = admitted(&mut request)?;
        let request = request.into_inner();
        let format = if request.format_hint.is_empty() {
            None
        } else {
            Some(
                vox_stt::RecordingFormat::from_hint(&request.format_hint)
                    .ok_or_else(|| Status::invalid_argument("Unsupported recording format hint"))?,
            )
        };
        if request.audio.is_empty() || request.audio.len() > self.bytes {
            return Err(Status::invalid_argument(
                "Audio must be nonempty and within the recording size limit",
            ));
        }
        let file = stage_recording(request.audio, slot).await?;
        let result = self
            .vox
            .transcribe(
                speech::RecordingRequest {
                    file,
                    model: request.model,
                    speech_context: request.speech_context,
                    word_timestamps: request.word_timestamps,
                    language: (!request.language.is_empty()).then_some(request.language),
                    temperature: request.temperature,
                    format,
                },
                true,
            )
            .await
            .map_err(speech_status)?;
        let annotation = self.vox.annotate_recording(&result).await;
        Ok(Response::new(wire::TranscribeResponse {
            model: speech::PARAKEET_MODEL.into(),
            text: result.text,
            language: result.language.unwrap_or_default(),
            duration_ms: speech::sample_milliseconds(result.duration_samples),
            processing_ms: result.processing_ms,
            segments: result
                .segments
                .into_iter()
                .map(|segment| speech::timestamps::Segment::from_samples(segment, 0).into_wire())
                .collect(),
            entities: annotation.entities.into_iter().map(Into::into).collect(),
            topics: annotation.topics,
            speech_context: result.speech_context.map(|context| context.into_wire()),
        }))
    }

    async fn annotate(
        &self,
        mut request: Request<wire::AnnotateRequest>,
    ) -> Result<Response<wire::AnnotateResponse>, Status> {
        let _slot = admitted(&mut request)?;
        let request = request.into_inner();
        let annotation = self
            .vox
            .annotate_text(&request.text, &request.language)
            .await
            .map_err(speech_status)?;
        Ok(Response::new(wire::AnnotateResponse {
            topics: annotation.topics,
            entities: annotation.entities.into_iter().map(Into::into).collect(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    #[test]
    fn unary_recording_honors_the_smaller_upload_limit() {
        assert_eq!(inline_recording_limit(123), 123);
        assert_eq!(inline_recording_limit(usize::MAX), 64 * 1024 * 1024);
    }

    #[test]
    fn maximum_inline_recording_fits_the_protobuf_envelope() {
        let bytes = 1024;
        let request = wire::TranscribeRequest {
            audio: vec![0; bytes],
            model: speech::PARAKEET_MODEL.into(),
            language: "en".into(),
            format_hint: "flac".into(),
            temperature: 0.3,
            word_timestamps: true,
            speech_context: true,
        };
        assert!(request.encoded_len() > bytes);
        assert!(request.encoded_len() <= bytes + RECORDING_ENVELOPE_BYTES);
    }
}
