use rtc::sdp::description::{media::MediaDescription, session::SessionDescription};
use tonic::Status;
use webrtc::peer_connection::{RTCIceCandidateInit, RTCSessionDescription};

const ICE_UFRAG: &str = "ice-ufrag";
const ICE_PASSWORD: &str = "ice-pwd";

pub(super) struct BundleTransport {
    tag: String,
    ufrag: String,
    media: Vec<Option<String>>,
}

impl BundleTransport {
    pub(super) fn remote_offer(
        offer: RTCSessionDescription,
    ) -> Result<(RTCSessionDescription, Option<Self>), Status> {
        let mut description = parse(&offer)?;
        let mut groups = bundle_groups(&description);
        let Some(members) = groups.next().filter(|_| groups.next().is_none()) else {
            return Ok((offer, None));
        };
        let members: Vec<_> = members.collect();
        drop(groups);
        let Some(tag) = members.first().copied() else {
            return Ok((offer, None));
        };
        let transport_sections: Vec<_> = description
            .media_descriptions
            .iter()
            .filter(|section| member(section, &members) && has_transport(section))
            .collect();
        let tagged = description
            .media_descriptions
            .iter()
            .find(|section| {
                media_attribute(section, "mid") == Some(tag)
                    && has_transport(section)
                    && section.attribute("bundle-only").is_none()
            })
            .ok_or_else(|| Status::invalid_argument("Invalid initial BUNDLE transport tag"))?;
        let (Some(ufrag), Some(password)) = credentials(&description, tagged) else {
            return Err(Status::invalid_argument(
                "Missing ICE credentials on BUNDLE transport",
            ));
        };
        if transport_sections
            .iter()
            .all(|section| credentials(&description, section) == (Some(ufrag), Some(password)))
        {
            return Ok((offer, None));
        }
        if !description
            .media_descriptions
            .first()
            .is_some_and(|first| std::ptr::eq(first, tagged))
            || tagged.attribute("inactive").is_some()
        {
            return Err(Status::invalid_argument(
                "Independent ICE credentials require the first active media section as the BUNDLE tag",
            ));
        }
        if description
            .media_descriptions
            .iter()
            .any(|section| has_transport(section) && !member(section, &members))
        {
            return Err(Status::invalid_argument(
                "RTC does not support independent media transports outside the BUNDLE group",
            ));
        }
        let mut credentials_by_ufrag = std::collections::BTreeMap::new();
        if transport_sections.iter().any(|section| {
            let (Some(ufrag), Some(password)) = credentials(&description, section) else {
                return true;
            };
            credentials_by_ufrag
                .insert(ufrag, password)
                .is_some_and(|existing| existing != password)
        }) {
            return Err(Status::invalid_argument(
                "Invalid initial BUNDLE ICE credentials",
            ));
        }
        let transport = Self {
            tag: tag.into(),
            ufrag: ufrag.into(),
            media: description
                .media_descriptions
                .iter()
                .map(|section| {
                    if !member(section, &members)
                        || (!has_transport(section) && section.attribute("bundle-only").is_none())
                    {
                        return None;
                    }
                    media_attribute(section, "mid").map(str::to_owned)
                })
                .collect(),
        };
        if description
            .attribute(ICE_UFRAG)
            .is_some_and(|value| value.as_str() != ufrag)
            || description
                .attribute(ICE_PASSWORD)
                .is_some_and(|value| value.as_str() != password)
        {
            return Err(Status::invalid_argument(
                "Conflicting session-level BUNDLE ICE credentials",
            ));
        }
        let member_ids: Vec<_> = members.into_iter().map(str::to_owned).collect();
        for section in &mut description.media_descriptions {
            let mid = media_attribute(section, "mid").unwrap_or_default();
            if mid == transport.tag || !member_ids.iter().any(|member| member == mid) {
                continue;
            }
            section.attributes.retain(|attribute| {
                !matches!(
                    attribute.key.as_str(),
                    ICE_UFRAG
                        | ICE_PASSWORD
                        | "candidate"
                        | "end-of-candidates"
                        | "remote-candidates"
                )
            });
        }
        let offer = RTCSessionDescription::offer(description.marshal())
            .map_err(|_| Status::invalid_argument("Invalid BUNDLE SDP offer"))?;
        Ok((offer, Some(transport)))
    }

    pub(super) fn verify_answer(&self, answer: &RTCSessionDescription) -> Result<(), Status> {
        if bundle_groups(&parse(answer)?)
            .next()
            .and_then(|mut group| group.next())
            != Some(self.tag.as_str())
        {
            return Err(Status::invalid_argument(
                "RTC answer selected a different BUNDLE transport",
            ));
        }
        Ok(())
    }

    pub(super) fn accepts_candidate(&self, candidate: &RTCIceCandidateInit) -> bool {
        let has_selected_credentials = match candidate.username_fragment.as_deref() {
            Some(ufrag) if ufrag == self.ufrag => true,
            Some(_) => return false,
            None => false,
        };
        let indexed_mid = match candidate.sdp_mline_index {
            Some(index) => match self.media.get(usize::from(index)) {
                Some(Some(mid)) => Some(mid.as_str()),
                Some(None) => return false,
                None => return false,
            },
            None => None,
        };
        if let (Some(named), Some(indexed)) = (candidate.sdp_mid.as_deref(), indexed_mid) {
            if named != indexed {
                return false;
            }
        }
        let mid = candidate.sdp_mid.as_deref().or(indexed_mid);
        mid.is_none_or(|mid| {
            mid == self.tag
                || (has_selected_credentials && self.media.iter().flatten().any(|item| item == mid))
        })
    }
}

fn parse(description: &RTCSessionDescription) -> Result<SessionDescription, Status> {
    description
        .unmarshal()
        .map_err(|_| Status::invalid_argument("Invalid RTC SDP"))
}

fn bundle_groups(
    description: &SessionDescription,
) -> impl Iterator<Item = std::str::SplitAsciiWhitespace<'_>> {
    description.attributes.iter().filter_map(|attribute| {
        let mut fields = attribute.value.as_deref()?.split_ascii_whitespace();
        (attribute.key == "group" && fields.next() == Some("BUNDLE")).then_some(fields)
    })
}

fn has_transport(media: &MediaDescription) -> bool {
    media.media_name.port.value != 0
}

fn member(media: &MediaDescription, members: &[&str]) -> bool {
    media_attribute(media, "mid").is_some_and(|mid| members.contains(&mid))
}

fn credentials<'a>(
    description: &'a SessionDescription,
    media: &'a MediaDescription,
) -> (Option<&'a str>, Option<&'a str>) {
    let value = |key| {
        media_attribute(media, key)
            .or_else(|| description.attribute(key).map(String::as_str))
            .filter(|value| !value.is_empty())
    };
    (value(ICE_UFRAG), value(ICE_PASSWORD))
}

fn media_attribute<'a>(media: &'a MediaDescription, name: &str) -> Option<&'a str> {
    media.attribute(name).flatten()
}

#[cfg(test)]
mod tests {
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
        assert!(BundleTransport::remote_offer(offer(
            "mic events",
            "datapassword12345678901",
            "voice",
        ))
        .is_err());
        assert!(
            BundleTransport::remote_offer(offer("mic", "datapassword12345678901", "data",))
                .is_err()
        );
        assert!(BundleTransport::remote_offer(offer(
            "events mic",
            "datapassword12345678901",
            "data",
        ))
        .is_err());
        assert!(BundleTransport::remote_offer(offer(
            "missing events",
            "datapassword12345678901",
            "data",
        ))
        .is_err());
    }
}
