//! Voice creation over gRPC requires authentication and registers a listable, deletable voice.

use crate::{isis, server::ServerInstance};
use std::path::Path;
use vox::grpc::wire;
use vox::grpc::wire::synthesis_service_client::SynthesisServiceClient;

/// Creates a voice from `sample` over gRPC, lists it, then deletes it.
pub(crate) async fn verify_grpc_voice_creation(server: &ServerInstance, sample: &Path) {
    let mut client = SynthesisServiceClient::connect(server.grpc.clone())
        .await
        .unwrap();
    let request = wire::CreateVoiceRequest {
        name: "Created over gRPC".into(),
        audio: tokio::fs::read(sample).await.unwrap(),
        language: "en-gb".into(),
        gender: "female".into(),
        reference_text: "An authorized test sample.".into(),
        ..Default::default()
    };
    assert_eq!(
        client
            .create_voice(request.clone())
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Unauthenticated
    );
    let unnamed = wire::CreateVoiceRequest {
        name: String::new(),
        ..request.clone()
    };
    assert_eq!(
        client
            .create_voice(isis::grpc_request(
                "/vox.SynthesisService/CreateVoice",
                unnamed
            ))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::InvalidArgument
    );
    let created = client
        .create_voice(isis::grpc_request(
            "/vox.SynthesisService/CreateVoice",
            request,
        ))
        .await
        .unwrap()
        .into_inner();
    let voice = created.voice.unwrap();
    assert!(voice.id.starts_with("voice_"));
    assert_eq!(voice.name, "Created over gRPC");
    assert_eq!(voice.language, "en-gb");
    assert_eq!(voice.gender, "female");
    assert!(voice.is_cloned);
    assert!(created.created_at > 0);
    let listed = client
        .list_voices(isis::grpc_request(
            "/vox.SynthesisService/ListVoices",
            wire::ListVoicesRequest::default(),
        ))
        .await
        .unwrap()
        .into_inner();
    assert!(listed.voices.iter().any(|listed| listed.id == voice.id));
    let deleted = client
        .delete_voice(isis::grpc_request(
            "/vox.SynthesisService/DeleteVoice",
            wire::DeleteVoiceRequest {
                id: voice.id.clone(),
            },
        ))
        .await
        .unwrap()
        .into_inner();
    assert!(deleted.deleted);
}

/// Creates a voice from a WAV above tonic's 4 MiB default message size and
/// below the 8 MiB voice limit, then deletes it.
pub(crate) async fn verify_grpc_voice_creation_above_the_default_message_size(
    server: &ServerInstance,
) {
    let audio = thirty_second_stereo_tone();
    assert!((4 << 20..8 << 20).contains(&audio.len()));
    let mut client = SynthesisServiceClient::connect(server.grpc.clone())
        .await
        .unwrap();
    let created = client
        .create_voice(isis::grpc_request(
            "/vox.SynthesisService/CreateVoice",
            wire::CreateVoiceRequest {
                name: "Large sample over gRPC".into(),
                audio,
                ..Default::default()
            },
        ))
        .await
        .unwrap()
        .into_inner();
    let id = created.voice.unwrap().id;
    client
        .delete_voice(isis::grpc_request(
            "/vox.SynthesisService/DeleteVoice",
            wire::DeleteVoiceRequest { id },
        ))
        .await
        .unwrap();
}

fn thirty_second_stereo_tone() -> Vec<u8> {
    const RATE: u32 = 48_000;
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut wav = std::io::Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
    for frame in 0..RATE * 30 {
        let phase = frame as f32 * 220.0 * std::f32::consts::TAU / RATE as f32;
        let sample = (phase.sin() * 0.5 * f32::from(i16::MAX)) as i16;
        writer.write_sample(sample).unwrap();
        writer.write_sample(sample).unwrap();
    }
    writer.finalize().unwrap();
    wav.into_inner()
}
