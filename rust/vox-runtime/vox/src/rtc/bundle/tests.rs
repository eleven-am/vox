use super::*;

fn offer(bundle: &str, data_password: &str, data_ufrag: &str) -> RTCSessionDescription {
    let lines = format!(
        "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\na=group:BUNDLE {bundle}\r\n\
         m=audio 9 UDP/TLS/RTP/SAVPF 111\r\nc=IN IP4 0.0.0.0\r\na=mid:mic\r\na=ice-ufrag:voice\r\na=ice-pwd:voicepassword1234567890\r\n\
         a=rtpmap:111 opus/48000/2\r\na=candidate:1 1 udp 100 127.0.0.1 9999 typ host\r\n\
         m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\nc=IN IP4 0.0.0.0\r\na=mid:events\r\n\
         a=ice-ufrag:{data_ufrag}\r\na=ice-pwd:{data_password}\r\na=sctp-port:5000\r\n\
         a=candidate:2 1 udp 100 127.0.0.1 9998 typ host\r\n"
    );
    RTCSessionDescription::offer(lines).unwrap()
}

#[test]
fn only_the_selected_transport_contributes_ice_candidates() {
    let (adapted, transport) =
        BundleTransport::remote_offer(offer("mic events", "datapassword12345678901", "data"))
            .unwrap();
    let transport = transport.unwrap();
    let parsed = adapted.unmarshal().unwrap();
    assert_eq!(
        parsed.attribute("group").map(String::as_str),
        Some("BUNDLE mic events")
    );
    assert_eq!(
        media_attribute(&parsed.media_descriptions[0], ICE_UFRAG),
        Some("voice")
    );
    assert!(parsed.media_descriptions[0]
        .attribute("candidate")
        .is_some());
    assert!(parsed.media_descriptions[1]
        .attribute("candidate")
        .is_none());
    assert!(parsed.media_descriptions[1].attribute(ICE_UFRAG).is_none());
    let mut candidate = RTCIceCandidateInit {
        sdp_mid: Some("events".into()),
        ..Default::default()
    };
    assert!(!transport.accepts_candidate(&candidate));
    candidate.username_fragment = Some("voice".into());
    assert!(transport.accepts_candidate(&candidate));
    candidate.username_fragment = Some("data".into());
    assert!(!transport.accepts_candidate(&candidate));
    candidate.sdp_mid = Some("mic".into());
    candidate.username_fragment = None;
    assert!(transport.accepts_candidate(&candidate));
}

#[test]
fn shared_credentials_are_unchanged_and_conflicting_passwords_are_rejected() {
    let original = offer("mic events", "voicepassword1234567890", "voice");
    let expected = original.sdp.clone();
    let (result, transport) = BundleTransport::remote_offer(original).unwrap();
    assert_eq!(result.sdp, expected);
    assert!(transport.is_none());
    assert!(BundleTransport::remote_offer(
        offer("mic events", "datapassword12345678901", "voice",)
    )
    .is_err());
    assert!(
        BundleTransport::remote_offer(offer("mic", "datapassword12345678901", "data",)).is_err()
    );
    assert!(
        BundleTransport::remote_offer(offer("events mic", "datapassword12345678901", "data",))
            .is_err()
    );
    assert!(BundleTransport::remote_offer(offer(
        "missing events",
        "datapassword12345678901",
        "data",
    ))
    .is_err());
}
