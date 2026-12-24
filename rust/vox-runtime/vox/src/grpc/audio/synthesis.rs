//! The gRPC `SynthesisService`: streamed speech synthesis and the saved
//! voices it can speak with.

use std::{pin::Pin, sync::Arc};

use tokio_stream::Stream;
use tonic::{Request, Response, Status};
use vox_tts::Event;

use crate::{
    grpc::{
        authenticate,
        status::{speech_status, voice_status},
        struct_json_map,
        wire::{
            self,
            synthesis_service_server::{SynthesisService, SynthesisServiceServer},
        },
    },
    speech, voices, Vox,
};

/// The synthesis service, requiring `key` when set; creating or deleting a
/// voice also requires voice storage's API key.
pub(in crate::grpc) fn synthesis_service(
    vox: Arc<Vox>,
    key: Option<String>,
) -> SynthesisServiceServer<Synthesis> {
    SynthesisServiceServer::new(Synthesis { vox, key })
}

/// Synthesizes speech and lists, creates and deletes saved voices.
pub(in crate::grpc) struct Synthesis {
    vox: Arc<Vox>,
    key: Option<String>,
}

impl Synthesis {
    fn authorized<T>(&self, request: Request<T>) -> Result<T, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        Ok(request.into_inner())
    }

    fn voice_managed<T>(&self, request: Request<T>) -> Result<T, Status> {
        let key =
            crate::auth::voice_access_key(self.key.as_deref()).map_err(Status::unavailable)?;
        authenticate(request.metadata(), Some(key))?;
        Ok(request.into_inner())
    }

    fn voice_store(&self) -> Result<&voices::Store, Status> {
        self.vox
            .tts
            .voice_store()
            .ok_or_else(|| Status::unavailable("Voice storage is not configured"))
    }
}

#[tonic::async_trait]
impl SynthesisService for Synthesis {
    type SynthesizeStream = Pin<Box<dyn Stream<Item = Result<wire::AudioChunk, Status>> + Send>>;

    async fn synthesize(
        &self,
        request: Request<wire::SynthesizeRequest>,
    ) -> Result<Response<Self::SynthesizeStream>, Status> {
        let request = self.authorized(request)?;
        let generation = crate::synthesis::generation_params(struct_json_map(
            request.params.unwrap_or_default(),
        ))
        .map_err(|error| speech_status(speech::Error::from(error)))?;
        let mut synthesis = self
            .vox
            .generate_speech(speech::SpeechRequest {
                input: request.input,
                model: request.model,
                voice: request.voice,
                speed: speech::synthesis_speed(request.speed),
                language: request.language,
                generation,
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
        let request = self.voice_managed(request)?;
        let store = self.voice_store()?;
        let registration = store
            .register(new_voice(request)?)
            .await
            .map_err(voice_status)?;
        Ok(Response::new(wire::CreateVoiceResponse {
            voice: Some(voice_info(registration.voice, false)),
            created_at: registration.created_at,
        }))
    }

    async fn delete_voice(
        &self,
        request: Request<wire::DeleteVoiceRequest>,
    ) -> Result<Response<wire::DeleteVoiceResponse>, Status> {
        let request = self.voice_managed(request)?;
        let store = self.voice_store()?;
        store.delete(&request.id).await.map_err(voice_status)?;
        Ok(Response::new(wire::DeleteVoiceResponse {
            id: request.id,
            deleted: true,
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

/// The voice a `CreateVoice` request describes. Empty optional fields are
/// unset; audio over the upload limit is invalid.
fn new_voice(request: wire::CreateVoiceRequest) -> Result<voices::NewVoice, Status> {
    if request.audio.len() > voices::MAX_SOURCE_BYTES {
        return Err(Status::invalid_argument("Voice audio is too large"));
    }
    let optional = |text: String| Some(text).filter(|text| !text.is_empty());
    Ok(voices::NewVoice {
        name: request.name,
        audio: request.audio,
        language: optional(request.language),
        gender: optional(request.gender),
        reference_text: optional(request.reference_text),
    })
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

    #[test]
    fn create_voice_requests_become_new_voices() {
        let voice = new_voice(wire::CreateVoiceRequest {
            name: "Reference".into(),
            audio: b"encoded".to_vec(),
            language: "en-gb".into(),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(voice.name, "Reference");
        assert_eq!(voice.audio, b"encoded");
        assert_eq!(voice.language.as_deref(), Some("en-gb"));
        assert_eq!(voice.gender, None);
        assert_eq!(voice.reference_text, None);
        let error = new_voice(wire::CreateVoiceRequest {
            audio: vec![0; voices::MAX_SOURCE_BYTES + 1],
            ..Default::default()
        })
        .err()
        .unwrap();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
    }
}
