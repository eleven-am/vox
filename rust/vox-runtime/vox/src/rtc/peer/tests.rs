use std::{
    net::{Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use rtc::{
    media_stream::MediaStreamTrack,
    rtp_transceiver::rtp_sender::{RTCRtpCodecParameters, RTCRtpEncodingParameters, RtpCodecKind},
};
use tokio::{sync::mpsc, time::timeout};
use webrtc::{
    data_channel::{DataChannel, DataChannelEvent},
    media_stream::track_local::static_rtp::TrackLocalStaticRTP,
    peer_connection::{MediaEngine, PeerConnection, PeerConnectionBuilder, RTCSessionDescription},
};

use super::{opus, Handler, Network, Peer, PeerEvent, PeerSetup};
use crate::grpc::wire;

#[tokio::test]
async fn offer_answer_trickle_ice_and_data_channel_round_trip_over_udp() {
    negotiate_audio_and_data_channel(false).await;
}

#[tokio::test]
async fn bundled_offer_with_independent_initial_ice_connects_audio_and_data() {
    negotiate_audio_and_data_channel(true).await;
}

async fn negotiate_audio_and_data_channel(independent_ice: bool) {
    timeout(Duration::from_secs(10), async {
        let udp = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
        let (client_events, mut client_ice) = mpsc::channel(64);
        let mut media = MediaEngine::default();
        media.register_codec(RTCRtpCodecParameters { rtp_codec: opus(), payload_type: 109 }, RtpCodecKind::Audio).unwrap();
        let client = PeerConnectionBuilder::new()
            .with_udp_addrs(vec![udp])
            .with_media_engine(media)
            .with_handler(Arc::new(Handler::new(client_events, Some(1))))
            .build().await.unwrap();
        let data = client.create_data_channel("vox-events", None).await.unwrap();
        let client_track = Arc::new(TrackLocalStaticRTP::new(MediaStreamTrack::new(
            "browser".into(), "mic".into(), "mic".into(), RtpCodecKind::Audio,
            vec![RTCRtpEncodingParameters { codec: opus(), ..Default::default() }],
        )));
        client.add_track(client_track).await.unwrap();
        let offer = client.create_offer(None).await.unwrap();
        client.set_local_description(offer.clone()).await.unwrap();
        let mut description = offer.unmarshal().unwrap();
        if independent_ice {
            let application = description.media_descriptions.iter_mut()
                .find(|media| media.media_name.media == "application").unwrap();
            for attribute in &mut application.attributes {
                if attribute.key == "ice-ufrag" {
                    attribute.value = Some("appOnlyUfrag".into());
                } else if attribute.key == "ice-pwd" {
                    attribute.value = Some("independentDataIcePassword".into());
                }
            }
        }
        let (server_events, mut callbacks) = mpsc::channel(64);
        let (server, answer) = Peer::answer(wire::RtcSessionDescription {
            r#type: "offer".into(),
            sdp: description.marshal(),
        }, PeerSetup {
            generation: Some(1), ice: Vec::new(), network: Network { udp, trace_negotiation: false }, events: server_events,
        }).await.expect("initial BUNDLE offer must receive an answer");
        assert_eq!(server.payload_type, 109);
        assert!(answer.sdp.lines().any(|line| line == "a=setup:passive"));
        client.set_remote_description(RTCSessionDescription::answer(answer.sdp).unwrap()).await.unwrap();
        let channel = loop {
            tokio::select! {
                Some(event) = client_ice.recv() => if let PeerEvent::Candidate { candidate: Some(candidate), .. } = event {
                    server.add_candidate(Some(candidate)).await.unwrap();
                },
                Some(event) = callbacks.recv() => match event {
                    PeerEvent::Candidate { candidate: Some(candidate), .. } => client.add_ice_candidate(candidate).await.unwrap(),
                    PeerEvent::Data { channel, .. } => break channel,
                    PeerEvent::Closed { reason, .. } => panic!("RTC closed before data exchange: {reason}"),
                    _ => (),
                }
            }
        };
        loop {
            match data.poll().await {
                Some(DataChannelEvent::OnOpen) => break,
                Some(DataChannelEvent::OnClose | DataChannelEvent::OnError) | None => panic!("client data did not open"),
                _ => (),
            }
        }
        data.send_text("browser says hello").await.unwrap();
        assert_channel_text(&channel, b"browser says hello").await;
        channel.send_text("server says hello").await.unwrap();
        assert_channel_text(&data, b"server says hello").await;
        client.close().await.unwrap();
        server.close().await;
    }).await.expect("loopback WebRTC handshake or data transfer timed out");
}

async fn assert_channel_text(channel: &Arc<dyn DataChannel>, expected: &[u8]) {
    loop {
        match channel.poll().await {
            Some(DataChannelEvent::OnMessage(msg)) => {
                assert!(msg.is_string);
                assert_eq!(&msg.data[..], expected);
                return;
            }
            Some(DataChannelEvent::OnClose | DataChannelEvent::OnError) | None => {
                panic!("data channel closed")
            }
            _ => (),
        }
    }
}
