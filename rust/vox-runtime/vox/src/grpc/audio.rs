use std::{pin::Pin, sync::Arc};

use tokio::{io::AsyncWriteExt, sync::Semaphore};
use tokio_stream::Stream;
use tonic::{Request, Response, Status};
use vox_tts::Event;

use super::{authenticate, wire};
use crate::{speech, system, voices, Vox};
use wire::{
    health_service_server::{HealthService, HealthServiceServer},
    synthesis_service_server::{SynthesisService, SynthesisServiceServer},
    transcription_service_server::{TranscriptionService, TranscriptionServiceServer},
};

const RECORDING_BYTES: usize = 16 * 1024 * 1024;
const RECORDING_SLOTS: usize = 2;

pub(super) fn health_service(key: Option<String>) -> HealthServiceServer<Health> {
    HealthServiceServer::new(Health { key })
}

pub(super) fn synthesis_service(
    vox: Arc<Vox>,
    key: Option<String>,
) -> SynthesisServiceServer<Audio> {
    SynthesisServiceServer::new(Audio::new(vox, key))
}

pub(super) fn transcription_service(
    vox: Arc<Vox>,
    key: Option<String>,
) -> TranscriptionServiceServer<Audio> {
    TranscriptionServiceServer::new(Audio::new(vox, key))
        .max_decoding_message_size(RECORDING_BYTES + 64 * 1024)
}

pub(super) struct Health {
    key: Option<String>,
}

#[tonic::async_trait]
impl HealthService for Health {
    async fn health(
        &self,
        request: Request<wire::HealthRequest>,
    ) -> Result<Response<wire::HealthResponse>, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        Ok(Response::new(wire::HealthResponse {
            status: system::health().status.into(),
        }))
    }

    async fn list_loaded(
        &self,
        request: Request<wire::ListLoadedRequest>,
    ) -> Result<Response<wire::ListLoadedResponse>, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        Err(Status::unimplemented(
            "Loaded-model accounting is not available",
        ))
    }
}

pub(super) struct Audio {
    vox: Arc<Vox>,
    key: Option<String>,
    recordings: Semaphore,
}

impl Audio {
    fn new(vox: Arc<Vox>, key: Option<String>) -> Self {
        Self {
            vox,
            key,
            recordings: Semaphore::new(RECORDING_SLOTS),
        }
    }

    fn authorized<T>(&self, request: Request<T>) -> Result<T, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        Ok(request.into_inner())
    }
}

#[tonic::async_trait]
impl SynthesisService for Audio {
    type SynthesizeStream = Pin<Box<dyn Stream<Item = Result<wire::AudioChunk, Status>> + Send>>;

    async fn synthesize(
        &self,
        request: Request<wire::SynthesizeRequest>,
    ) -> Result<Response<Self::SynthesizeStream>, Status> {
        let request = self.authorized(request)?;
        if request
            .params
            .is_some_and(|params| !params.fields.is_empty())
        {
            return Err(Status::invalid_argument(
                "Synthesis parameters are not supported by this engine",
            ));
        }
        let mut synthesis = self
            .vox
            .generate_speech(speech::SpeechRequest {
                input: request.input,
                model: request.model,
                voice: request.voice,
                speed: speech::synthesis_speed(request.speed),
                language: request.language,
            })
            .await
            .map_err(speech_status)?;
        let stream = async_stream::try_stream! {
            let mut last = None;
            loop {
                match synthesis.next_event().await.map_err(speech::Error::from).map_err(speech_status)? {
                    Some(Event::Audio(audio)) => {
                        if let Some(previous) = last.replace(raw_chunk(audio)) {
                            yield previous;
                        }
                    }
                    Some(Event::SpanStarted { .. } | Event::SpanSized { .. }) => {}
                    Some(Event::Completed { .. }) => {
                        let mut final_chunk = last.take().ok_or_else(|| Status::internal("No synthesized audio"))?;
                        final_chunk.is_final = true;
                        yield final_chunk;
                        break;
                    }
                    None => Err(Status::internal("Synthesis ended without completion"))?,
                }
            }
        };
        Ok(Response::new(Box::pin(stream)))
    }

    async fn list_voices(
        &self,
        request: Request<wire::ListVoicesRequest>,
    ) -> Result<Response<wire::ListVoicesResponse>, Status> {
        let request = self.authorized(request)?;
        let requested = (!request.model.is_empty()).then_some(request.model.as_str());
        let voices = self
            .vox
            .tts
            .list_voices(requested)
            .await
            .map_err(voice_status)?;
        Ok(Response::new(wire::ListVoicesResponse {
            voices: voices.into_iter().map(voice_info).collect(),
        }))
    }

    async fn create_voice(
        &self,
        request: Request<wire::CreateVoiceRequest>,
    ) -> Result<Response<wire::CreateVoiceResponse>, Status> {
        self.authorized(request)?;
        Err(Status::unimplemented(
            "This RPC cannot carry the consent attestation required for storing a voice",
        ))
    }

    async fn delete_voice(
        &self,
        request: Request<wire::DeleteVoiceRequest>,
    ) -> Result<Response<wire::DeleteVoiceResponse>, Status> {
        let request = self.authorized(request)?;
        let store = self
            .vox
            .tts
            .voice_store()
            .ok_or_else(|| Status::unavailable("Voice storage is not configured"))?;
        store.delete(&request.id).await.map_err(voice_status)?;
        Ok(Response::new(wire::DeleteVoiceResponse {
            id: request.id,
            deleted: true,
        }))
    }
}

#[tonic::async_trait]
impl TranscriptionService for Audio {
    async fn transcribe(
        &self,
        request: Request<wire::TranscribeRequest>,
    ) -> Result<Response<wire::TranscribeResponse>, Status> {
        let request = self.authorized(request)?;
        if request.word_timestamps || request.speech_context {
            return Err(Status::unimplemented(
                "Word timestamps and speech context are not available",
            ));
        }
        if request.temperature != 0.0 {
            return Err(Status::invalid_argument(
                "Parakeet supports only temperature=0",
            ));
        }
        if !request.language.is_empty() || !request.format_hint.is_empty() {
            return Err(Status::unimplemented(
                "Explicit language and decoder format hints are not available",
            ));
        }
        if request.audio.is_empty() || request.audio.len() > RECORDING_BYTES {
            return Err(Status::invalid_argument(
                "Audio must be nonempty and within the recording size limit",
            ));
        }
        let _slot = self
            .recordings
            .try_acquire()
            .map_err(|_| Status::resource_exhausted("Recording capacity is full"))?;
        let file =
            tempfile::tempfile().map_err(|_| Status::internal("Could not stage recording"))?;
        let mut file = tokio::fs::File::from_std(file);
        file.write_all(&request.audio)
            .await
            .map_err(|_| Status::internal("Could not stage recording"))?;
        file.flush()
            .await
            .map_err(|_| Status::internal("Could not flush recording"))?;
        drop(request.audio);
        let result = self
            .vox
            .transcribe(
                speech::RecordingRequest {
                    file: file.into_std().await,
                    model: request.model,
                },
                true,
            )
            .await
            .map_err(speech_status)?;
        Ok(Response::new(wire::TranscribeResponse {
            model: speech::PARAKEET_MODEL.into(),
            text: result.text,
            duration_ms: speech::sample_milliseconds(result.duration_samples),
            processing_ms: result.processing_ms,
            segments: result
                .segments
                .into_iter()
                .map(|segment| wire::TranscriptSegment {
                    text: segment.text,
                    start_ms: speech::sample_milliseconds(segment.start_sample),
                    end_ms: speech::sample_milliseconds(segment.end_sample),
                    words: Vec::new(),
                })
                .collect(),
            ..Default::default()
        }))
    }

    async fn annotate(
        &self,
        request: Request<wire::AnnotateRequest>,
    ) -> Result<Response<wire::AnnotateResponse>, Status> {
        self.authorized(request)?;
        Err(Status::unimplemented("Text annotation is not available"))
    }
}

fn raw_chunk(audio: vox_tts::Pcm) -> wire::AudioChunk {
    wire::AudioChunk {
        audio: audio
            .samples
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        sample_rate: audio.sample_rate as i32,
        is_final: false,
    }
}

fn voice_info(voice: voices::Metadata) -> wire::VoiceInfo {
    wire::VoiceInfo {
        id: voice.id,
        name: voice.name,
        model: voice.model.into(),
        language: voice.language.into(),
        is_cloned: voice.is_cloned,
        ..Default::default()
    }
}

fn speech_status(error: speech::Error) -> Status {
    match error {
        speech::Error::Invalid(reason) => Status::invalid_argument(reason),
        speech::Error::Busy => Status::resource_exhausted("Speech capacity is full"),
        speech::Error::Unavailable => Status::unavailable("Speech engine unavailable"),
        speech::Error::Internal => Status::internal("Speech request failed"),
    }
}

fn voice_status(error: voices::Error) -> Status {
    match error {
        voices::Error::Invalid(reason) => Status::invalid_argument(reason),
        voices::Error::Missing => Status::not_found("Unknown voice ID"),
        voices::Error::Full | voices::Error::Busy => {
            Status::resource_exhausted("Voice storage capacity is full")
        }
        voices::Error::Unavailable => Status::unavailable("Voice storage is unavailable"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesis_messages_keep_python_float32_pcm() {
        let chunk = raw_chunk(vox_tts::Pcm {
            samples: vec![0.25, -0.75],
            sample_rate: 24_000,
        });
        assert_eq!(
            chunk.audio,
            [0.25f32.to_le_bytes(), (-0.75f32).to_le_bytes()].concat()
        );
        assert_eq!(chunk.sample_rate, 24_000);
        assert!(!chunk.is_final);
    }
}
