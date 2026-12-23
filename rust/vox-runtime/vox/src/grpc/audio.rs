use std::{io::Write, pin::Pin, sync::Arc};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio_stream::Stream;
use tonic::service::{interceptor::InterceptedService, Interceptor};
use tonic::{Request, Response, Status};
use vox_tts::Event;

use super::{authenticate, model_selection_status, wire};
use crate::{speech, system, voices, Vox};
use wire::{
    health_service_server::{HealthService, HealthServiceServer},
    synthesis_service_server::{SynthesisService, SynthesisServiceServer},
    transcription_service_server::{TranscriptionService, TranscriptionServiceServer},
};

const MAX_INLINE_RECORDING_BYTES: usize = 64 * 1024 * 1024;
const RECORDING_ENVELOPE_BYTES: usize = 64 * 1024;
const RECORDING_SLOTS: usize = 2;

pub(super) fn health_service(vox: Arc<Vox>, key: Option<String>) -> HealthServiceServer<Health> {
    HealthServiceServer::new(Health { vox, key })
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
    upload_bytes: usize,
) -> InterceptedService<TranscriptionServiceServer<Transcription>, TranscriptionAdmission> {
    let bytes = inline_recording_limit(upload_bytes);
    let service = TranscriptionServiceServer::new(Transcription { vox, bytes })
        .max_decoding_message_size(bytes + RECORDING_ENVELOPE_BYTES);
    InterceptedService::new(
        service,
        TranscriptionAdmission {
            key,
            slots: Arc::new(Semaphore::new(RECORDING_SLOTS)),
        },
    )
}

fn inline_recording_limit(upload_bytes: usize) -> usize {
    upload_bytes.min(MAX_INLINE_RECORDING_BYTES)
}

#[derive(Clone)]
pub(super) struct TranscriptionAdmission {
    key: Option<String>,
    slots: Arc<Semaphore>,
}

#[derive(Clone)]
struct AdmittedRequest {
    _permit: Arc<OwnedSemaphorePermit>,
}

impl Interceptor for TranscriptionAdmission {
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        let permit =
            self.slots.clone().try_acquire_owned().map_err(|_| {
                Status::resource_exhausted("Transcription request capacity is full")
            })?;
        request.extensions_mut().insert(AdmittedRequest {
            _permit: Arc::new(permit),
        });
        Ok(request)
    }
}

pub(super) struct Transcription {
    vox: Arc<Vox>,
    bytes: usize,
}

fn admitted<T>(request: &mut Request<T>) -> Result<AdmittedRequest, Status> {
    request
        .extensions_mut()
        .remove::<AdmittedRequest>()
        .ok_or_else(|| Status::internal("Missing transcription request admission"))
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

pub(super) struct Health {
    vox: Arc<Vox>,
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
        let models = self
            .vox
            .loaded_models()
            .models
            .into_iter()
            .map(|model| wire::LoadedModel {
                name: model.name.into(),
                tag: model.tag.into(),
                r#type: model.kind.into(),
                device: model.device.into(),
                vram_bytes: model
                    .vram_bytes
                    .and_then(|value| i64::try_from(value).ok())
                    .unwrap_or_default(),
                loaded_at: model.loaded_at,
                last_used: model.last_used,
                ref_count: i32::try_from(model.ref_count).unwrap_or(i32::MAX),
            })
            .collect();
        Ok(Response::new(wire::ListLoadedResponse { models }))
    }
}

pub(super) struct Audio {
    vox: Arc<Vox>,
    key: Option<String>,
}

impl Audio {
    fn new(vox: Arc<Vox>, key: Option<String>) -> Self {
        Self { vox, key }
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
            .list_voices(requested)
            .await
            .map_err(voice_status)?;
        Ok(Response::new(wire::ListVoicesResponse {
            voices: voices
                .into_iter()
                .map(|voice| voice_info(voice, requested.is_none()))
                .collect(),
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
        let key =
            crate::auth::voice_access_key(self.key.as_deref()).map_err(Status::unavailable)?;
        authenticate(request.metadata(), Some(key))?;
        let request = request.into_inner();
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

fn voice_info(voice: voices::Metadata, include_model: bool) -> wire::VoiceInfo {
    wire::VoiceInfo {
        id: voice.id,
        name: voice.name,
        model: if include_model {
            voice.model.into()
        } else {
            String::new()
        },
        language: voice.language.unwrap_or_default(),
        gender: voice.gender.unwrap_or_default(),
        description: voice.description.unwrap_or_default(),
        is_cloned: voice.is_cloned,
    }
}

fn speech_status(error: speech::Error) -> Status {
    match error {
        speech::Error::Invalid(reason) => Status::invalid_argument(reason),
        speech::Error::ModelSelection(error) => model_selection_status(error),
        speech::Error::Busy => Status::resource_exhausted("Speech capacity is full"),
        speech::Error::Unavailable => Status::unavailable("Speech engine unavailable"),
        speech::Error::Internal => Status::internal("Speech request failed"),
    }
}

fn voice_status(error: voices::Error) -> Status {
    match error {
        voices::Error::Invalid(reason) => Status::invalid_argument(reason),
        voices::Error::ModelSelection(error) => model_selection_status(error),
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
    use axum::{
        body::{Body, Bytes},
        http::Request as HttpRequest,
    };
    use prost::Message;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tower::Service;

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

    #[tokio::test]
    async fn unauthorized_and_over_capacity_transcription_do_not_poll_the_body() {
        let admission = TranscriptionAdmission {
            key: Some("example".into()),
            slots: Arc::new(Semaphore::new(RECORDING_SLOTS)),
        };
        let slots = admission.slots.clone();
        let router = axum::Router::new().fallback(|request: HttpRequest<Body>| async {
            let permit = request
                .extensions()
                .get::<AdmittedRequest>()
                .expect("missing admission");
            let _permit = permit.clone();
            let data = axum::body::to_bytes(request.into_body(), 1).await.unwrap();
            assert_eq!(data.as_ref(), b"x");
        });
        let mut service = InterceptedService::new(router, admission);
        for (api_key, expected) in [(None, "16"), (Some("example"), "8")] {
            let held = api_key.map(|_| {
                (0..RECORDING_SLOTS)
                    .map(|_| slots.clone().try_acquire_owned().unwrap())
                    .collect::<Vec<_>>()
            });
            let polled = Arc::new(AtomicBool::new(false));
            let observed = polled.clone();
            let body = Body::from_stream(async_stream::stream! {
                observed.store(true, Ordering::SeqCst);
                yield Ok::<Bytes, std::io::Error>(Bytes::new());
            });
            let mut request = HttpRequest::post("/vox.TranscriptionService/Transcribe");
            if let Some(api_key) = api_key {
                request = request.header("x-api-key", api_key);
            }
            let response = service.call(request.body(body).unwrap()).await.unwrap();
            assert_eq!(response.headers()["grpc-status"], expected);
            assert!(
                !polled.load(Ordering::SeqCst),
                "rejected request body was polled"
            );
            drop(held);
        }
        let request = HttpRequest::post("/vox.TranscriptionService/Transcribe")
            .header("x-api-key", "example")
            .body(Body::from("x"))
            .unwrap();
        assert_eq!(service.call(request).await.unwrap().status(), 200);
        assert_eq!(slots.available_permits(), RECORDING_SLOTS);
    }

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
