//! The gRPC `SynthesisService`: streamed speech synthesis and the saved
//! voices it can speak with.

mod encoded;

use encoded::encoded_stream;
use std::{pin::Pin, sync::Arc};

use tokio_stream::{Stream, StreamExt};
use tonic::{Request, Response, Status};
use tracing::Instrument;
use vox_tts::Event;

use crate::{
    grpc::{
        status::{speech_status, voice_status},
        struct_json_map,
        wire::{
            self,
            synthesis_service_server::{SynthesisService, SynthesisServiceServer},
        },
    },
    speech::{self, encoder::Codec, pcm},
    voices, Vox,
};

const VOICE_ENVELOPE_BYTES: usize = 64 * 1024;

/// The synthesis service. Its request messages may
/// carry a voice sample of up to `voices::source_limit(upload_bytes)` bytes,
/// the smaller of `upload_bytes` and the voice size limit, plus a 64 KiB
/// envelope; the voice store enforces the exact sample limit when a voice is
/// created.
pub(in crate::grpc) fn synthesis_service(
    vox: Arc<Vox>,
    upload_bytes: usize,
) -> SynthesisServiceServer<Synthesis> {
    SynthesisServiceServer::new(Synthesis { vox })
        .max_decoding_message_size(request_message_limit(upload_bytes))
}

/// The largest request message the service decodes: a voice sample within
/// both the voice size limit and `upload_bytes`, plus the request's other
/// fields.
fn request_message_limit(upload_bytes: usize) -> usize {
    voices::source_limit(upload_bytes) + VOICE_ENVELOPE_BYTES
}

/// Synthesizes speech and lists, creates and deletes saved voices.
pub(in crate::grpc) struct Synthesis {
    vox: Arc<Vox>,
}

impl Synthesis {
    fn voice_store(&self) -> Result<&voices::Store, Status> {
        self.vox
            .tts
            .voice_store()
            .ok_or_else(|| Status::unavailable("Voice storage is not configured"))
    }
}

#[tonic::async_trait]
impl SynthesisService for Synthesis {
    type SynthesizeStream = AudioStream;

    async fn synthesize(
        &self,
        request: Request<wire::SynthesizeRequest>,
    ) -> Result<Response<Self::SynthesizeStream>, Status> {
        let id = request
            .metadata()
            .get("x-request-id")
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| uuid::Uuid::new_v4().simple().to_string());
        synthesize(request, |input| self.vox.generate_speech(input))
            .instrument(tracing::info_span!("request", rid = %id))
            .await
    }

    async fn list_voices(
        &self,
        request: Request<wire::ListVoicesRequest>,
    ) -> Result<Response<wire::ListVoicesResponse>, Status> {
        let request = request.into_inner();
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
        let request = request.into_inner();
        let store = self.voice_store()?;
        let registration = store.register(request.into()).await.map_err(voice_status)?;
        Ok(Response::new(wire::CreateVoiceResponse {
            voice: Some(voice_info(registration.voice, false)),
            created_at: registration.created_at,
        }))
    }

    async fn delete_voice(
        &self,
        request: Request<wire::DeleteVoiceRequest>,
    ) -> Result<Response<wire::DeleteVoiceResponse>, Status> {
        let request = request.into_inner();
        let store = self.voice_store()?;
        store.delete(&request.id).await.map_err(voice_status)?;
        Ok(Response::new(wire::DeleteVoiceResponse {
            id: request.id,
            deleted: true,
        }))
    }
}

type AudioStream = Pin<Box<dyn Stream<Item = Result<wire::AudioChunk, Status>> + Send>>;

async fn synthesize<F>(
    request: Request<wire::SynthesizeRequest>,
    generate: impl FnOnce(speech::SpeechRequest) -> F,
) -> Result<Response<AudioStream>, Status>
where
    F: std::future::Future<Output = Result<vox_tts::Synthesis, speech::Error>>,
{
    let request = request.into_inner();
    let format = wire::SpeechFormat::try_from(request.format)
        .map_err(|_| Status::invalid_argument("Unknown speech format"))?;
    let generation =
        crate::synthesis::generation_params(struct_json_map(request.params.unwrap_or_default()))
            .map_err(|error| speech_status(speech::Error::from(error)))?;
    let synthesis = generate(speech::SpeechRequest {
        input: request.input,
        model: request.model,
        voice: request.voice,
        speed: speech::synthesis_speed(request.speed),
        language: request.language,
        generation,
    })
    .await
    .map_err(speech_status)?;
    let codec = match format {
        wire::SpeechFormat::Pcm => return Ok(Response::new(finalize(raw_chunks(synthesis)))),
        wire::SpeechFormat::Mp3 => Codec::Mp3,
        wire::SpeechFormat::Opus => Codec::OggOpus,
    };
    let pcm = pcm::packets(synthesis);
    let packets = codec.encode(pcm).map_err(speech_status)?;
    let chunks = packets.map(move |packet| {
        packet.map_err(speech_status).map(|bytes| wire::AudioChunk {
            audio: bytes.to_vec(),
            sample_rate: codec.sample_rate() as i32,
            is_final: false,
            format: format as i32,
        })
    });
    Ok(Response::new(encoded_stream(chunks)))
}

/// Hold back one chunk to mark only the last successful chunk `is_final`.
/// An upstream error ends the stream without a final chunk. An empty stream
/// fails with `INTERNAL`.
fn finalize(
    chunks: impl Stream<Item = Result<wire::AudioChunk, Status>> + Send + 'static,
) -> AudioStream {
    Box::pin(async_stream::try_stream! {
        tokio::pin!(chunks);
        let mut last = None;
        while let Some(chunk) = chunks.next().await {
            if let Some(previous) = last.replace(chunk?) {
                yield previous;
            }
        }
        let mut final_chunk = last.ok_or_else(|| Status::internal("No synthesized audio"))?;
        final_chunk.is_final = true;
        yield final_chunk;
    })
}

fn raw_chunks(
    mut synthesis: vox_tts::Synthesis,
) -> impl Stream<Item = Result<wire::AudioChunk, Status>> {
    async_stream::try_stream! {
        loop {
            match synthesis.next_event().await.map_err(speech::Error::from).map_err(speech_status)? {
                Some(Event::Audio(audio)) => yield raw_chunk(audio),
                Some(Event::SpanStarted { .. } | Event::SpanSized { .. }) => {}
                Some(Event::Completed { .. }) => break,
                None => Err(Status::internal("Synthesis ended without completion"))?,
            }
        }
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
        format: wire::SpeechFormat::Pcm as i32,
    }
}

impl From<wire::CreateVoiceRequest> for voices::NewVoice {
    fn from(request: wire::CreateVoiceRequest) -> Self {
        Self {
            name: request.name,
            audio: request.audio,
            language: Some(request.language),
            gender: Some(request.gender),
            reference_text: Some(request.reference_text),
        }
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

#[cfg(test)]
mod stream_tests;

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
    fn create_voice_requests_move_their_fields_into_new_voices() {
        let voice = voices::NewVoice::from(wire::CreateVoiceRequest {
            name: "Reference".into(),
            audio: b"encoded".to_vec(),
            language: "en-gb".into(),
            gender: "female".into(),
            reference_text: "A phrase.".into(),
            ..Default::default()
        });
        assert_eq!(voice.name, "Reference");
        assert_eq!(voice.audio, b"encoded");
        assert_eq!(voice.language.as_deref(), Some("en-gb"));
        assert_eq!(voice.gender.as_deref(), Some("female"));
        assert_eq!(voice.reference_text.as_deref(), Some("A phrase."));
    }

    #[test]
    fn the_request_limit_admits_a_voice_sample_of_the_voice_limit_over_the_tonic_default() {
        const TONIC_DEFAULT_BYTES: usize = 4 * 1024 * 1024;
        let limit = request_message_limit(crate::http::DEFAULT_UPLOAD_BYTES);
        assert!(limit >= voices::MAX_SOURCE_BYTES + VOICE_ENVELOPE_BYTES);
        assert!(limit > TONIC_DEFAULT_BYTES);
    }

    #[test]
    fn the_request_limit_follows_a_smaller_configured_upload_limit() {
        assert_eq!(
            request_message_limit(1024 * 1024),
            1024 * 1024 + VOICE_ENVELOPE_BYTES
        );
    }
}
