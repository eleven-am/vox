//! BUNDLE offers whose media sections carry their own ICE credentials:
//! choosing the one transport the answer keeps and checking answers and
//! candidates against it.

use rtc::sdp::description::{media::MediaDescription, session::SessionDescription};
use webrtc::peer_connection::{RTCIceCandidateInit, RTCSessionDescription};

use crate::conversation::Error;

const ICE_UFRAG: &str = "ice-ufrag";
const ICE_PASSWORD: &str = "ice-pwd";

/// The single ICE transport of a BUNDLE offer whose media sections carry
/// their own ICE credentials, and the media sections it carries.
pub(super) struct BundleTransport {
    tag: String,
    ufrag: String,
    media: Vec<Option<String>>,
}

impl BundleTransport {
    /// The offer to apply and, when its BUNDLE members have independent ICE
    /// credentials, the transport the answer must keep: the other members'
    /// credentials and candidates are removed. Fails with [`Error::Invalid`]
    /// for an offer this server cannot bundle.
    pub(super) fn remote_offer(
        offer: RTCSessionDescription,
    ) -> Result<(RTCSessionDescription, Option<Self>), Error> {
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
        let tagged = description
            .media_descriptions
            .iter()
            .find(|section| {
                media_attribute(section, "mid") == Some(tag)
                    && has_transport(section)
                    && section.attribute("bundle-only").is_none()
            })
            .ok_or_else(|| Error::Invalid("Invalid initial BUNDLE transport tag".into()))?;
        let (Some(ufrag), Some(password)) = credentials(&description, tagged) else {
            return Err(Error::Invalid(
                "Missing ICE credentials on BUNDLE transport".into(),
            ));
        };
        if transport_sections(&description)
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
            return Err(Error::Invalid("Independent ICE credentials require the first active media section as the BUNDLE tag".into()));
        }
        if transport_sections(&description).any(|section| !member(section, &members)) {
            return Err(Error::Invalid(
                "RTC does not support independent media transports outside the BUNDLE group".into(),
            ));
        }
        let mut credentials_by_ufrag = std::collections::BTreeMap::new();
        if transport_sections(&description).any(|section| {
            let (Some(ufrag), Some(password)) = credentials(&description, section) else {
                return true;
            };
            credentials_by_ufrag
                .insert(ufrag, password)
                .is_some_and(|existing| existing != password)
        }) {
            return Err(Error::Invalid(
                "Invalid initial BUNDLE ICE credentials".into(),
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
            return Err(Error::Invalid(
                "Conflicting session-level BUNDLE ICE credentials".into(),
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
            .map_err(|_| Error::Invalid("Invalid BUNDLE SDP offer".into()))?;
        Ok((offer, Some(transport)))
    }

    /// Fails unless the answer bundles on the offer's transport tag.
    pub(super) fn verify_answer(&self, answer: &RTCSessionDescription) -> Result<(), Error> {
        if bundle_groups(&parse(answer)?)
            .next()
            .and_then(|mut group| group.next())
            != Some(self.tag.as_str())
        {
            return Err(Error::Invalid(
                "RTC answer selected a different BUNDLE transport".into(),
            ));
        }
        Ok(())
    }

    /// Whether a remote candidate belongs to the kept transport; candidates
    /// for the dropped members' transports are not added.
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

fn parse(description: &RTCSessionDescription) -> Result<SessionDescription, Error> {
    description
        .unmarshal()
        .map_err(|_| Error::Invalid("Invalid RTC SDP".into()))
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

fn transport_sections(description: &SessionDescription) -> impl Iterator<Item = &MediaDescription> {
    description
        .media_descriptions
        .iter()
        .filter(|section| has_transport(section))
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
mod tests;
