//! The gRPC `StreamingService`: live transcription of a streamed recording.

use std::{pin::Pin, sync::Arc, time::Duration};

use tokio::{sync::mpsc, time::timeout};
use tokio_stream::{wrappers::ReceiverStream, Stream};
use tonic::{Request, Response, Status, Streaming};

use super::{authenticate, wire};
use crate::{speech, streaming, Vox};
use wire::streaming_service_server::{StreamingService, StreamingServiceServer};
use wire::{stream_input::Msg as Input, stream_output::Msg as Output};

const MAX_GRPC_FRAME: usize = vox_stt::MAX_LIVE_ENCODED_BYTES + 4096;

/// The gRPC `StreamingService` over `vox`, requiring `key` when set and
/// accepting frames up to the largest live encoded payload.
pub(super) fn service(vox: Arc<Vox>, key: Option<String>) -> StreamingServiceServer<Service> {
    StreamingServiceServer::new(Service { vox, key }).max_decoding_message_size(MAX_GRPC_FRAME)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    #[test]
    fn maximum_encoded_payload_fits_the_transport_with_protobuf_overhead() {
        let frame = wire::StreamInput {
            msg: Some(Input::EncodedAudio(wire::EncodedAudioFrame {
                data: vec![0; vox_stt::MAX_LIVE_ENCODED_BYTES],
                format: "webm".into(),
            })),
        };
        assert!(frame.encoded_len() > vox_stt::MAX_LIVE_ENCODED_BYTES);
        assert!(frame.encoded_len() <= MAX_GRPC_FRAME);
    }
}

pub(super) struct Service {
    vox: Arc<Vox>,
    key: Option<String>,
}

#[tonic::async_trait]
impl StreamingService for Service {
    type StreamTranscribeStream =
        Pin<Box<dyn Stream<Item = Result<wire::StreamOutput, Status>> + Send>>;

    async fn stream_transcribe(
        &self,
        request: Request<Streaming<wire::StreamInput>>,
    ) -> Result<Response<Self::StreamTranscribeStream>, Status> {
        authenticate(request.metadata(), self.key.as_deref())?;
        let (sender, events) = mpsc::channel(8);
        let vox = self.vox.clone();
        tokio::spawn(async move {
            let result = tokio::select! {
                _ = sender.closed() => return,
                result = drive(vox, request.into_inner(), &sender) => result,
            };
            if let Err(error) = result {
                let _ = send(
                    &sender,
                    streaming::Event::Error {
                        message: error.message(),
                    },
                )
                .await;
            }
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(events))))
    }
}

async fn drive(
    vox: Arc<Vox>,
    mut client: Streaming<wire::StreamInput>,
    events: &mpsc::Sender<Result<wire::StreamOutput, Status>>,
) -> Result<(), speech::Error> {
    let config = match timeout(Duration::from_secs(5), client.message()).await {
        Ok(Ok(Some(message))) => match message.msg {
            Some(Input::Config(config)) => config,
            _ => return Err(speech::Error::Invalid("Send stream config first")),
        },
        _ => return Err(speech::Error::Invalid("Missing stream config")),
    };
    let (mut input, mut output) = streaming::Config {
        sample_rate: config.sample_rate,
        model: config.model,
        language: config.language,
        temperature: config.temperature,
        partials: config.partials,
        partial_window_ms: config.partial_window_ms,
        partial_stride_ms: config.partial_stride_ms,
        include_word_timestamps: config.include_word_timestamps,
        speech_context: config.speech_context,
    }
    .open(&vox)?;
    send(events, streaming::Event::Ready).await?;
    let read = async {
        while let Some(message) = client
            .message()
            .await
            .map_err(|_| speech::Error::Internal)?
        {
            let result = match message.msg {
                Some(Input::Audio(audio)) => input.pcm(&audio.pcm16, audio.sample_rate).await,
                Some(Input::EndOfStream(_)) => break,
                Some(Input::Config(_)) => {
                    Err(speech::Error::Invalid("Stream is already configured"))
                }
                Some(Input::OpusFrame(frame)) => {
                    input
                        .opus(&frame.data, frame.sample_rate, frame.channels)
                        .await
                }
                Some(Input::EncodedAudio(frame)) => input.encoded(&frame.data, &frame.format).await,
                None => continue,
            };
            match result {
                Ok(()) => (),
                Err(error @ speech::Error::Invalid(_)) => {
                    send(
                        events,
                        streaming::Event::Error {
                            message: error.message(),
                        },
                    )
                    .await?;
                }
                Err(error) => return Err(error),
            }
        }
        input.finish().await
    };
    let write = async {
        while let Some(event) = output.next().await? {
            send(events, event).await?;
        }
        Ok::<(), speech::Error>(())
    };
    tokio::try_join!(read, write)?;
    Ok(())
}

async fn send(
    events: &mpsc::Sender<Result<wire::StreamOutput, Status>>,
    event: streaming::Event,
) -> Result<(), speech::Error> {
    let msg = match event {
        streaming::Event::Ready => Output::Ready(wire::StreamReady {}),
        streaming::Event::SpeechStarted { timestamp_ms } => {
            Output::SpeechStarted(wire::StreamSpeechStarted { timestamp_ms })
        }
        streaming::Event::SpeechStopped { timestamp_ms } => {
            Output::SpeechStopped(wire::StreamSpeechStopped { timestamp_ms })
        }
        streaming::Event::Transcript(transcript) => {
            Output::Transcript(wire::StreamTranscriptResult {
                text: transcript.text,
                is_partial: transcript.is_partial,
                start_ms: transcript.start_ms,
                end_ms: transcript.end_ms,
                audio_duration_ms: transcript.audio_duration_ms,
                processing_duration_ms: transcript.processing_duration_ms,
                model: transcript.model.into(),
                words: transcript
                    .words
                    .into_iter()
                    .map(|word| word.into_wire())
                    .collect(),
                segments: transcript
                    .segments
                    .into_iter()
                    .map(|segment| segment.timing.into_wire())
                    .collect(),
                entities: transcript.entities.into_iter().map(Into::into).collect(),
                topics: transcript.topics,
                speech_context: transcript.speech_context,
                eou_probability: None,
            })
        }
        streaming::Event::Error { message } => Output::Error(wire::StreamErrorMessage {
            message: message.into(),
        }),
        streaming::Event::Done => return Ok(()),
    };
    timeout(
        Duration::from_secs(2),
        events.send(Ok(wire::StreamOutput { msg: Some(msg) })),
    )
    .await
    .map_err(|_| speech::Error::Unavailable)?
    .map_err(|_| speech::Error::Unavailable)
}
