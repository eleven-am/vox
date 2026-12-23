//! Decoding PondSocket client commands into RTC control and conversation
//! commands.

use base64::{engine::general_purpose::STANDARD, Engine};
use serde::Deserialize;
use serde_json::Value;
use webrtc::peer_connection::RTCIceCandidateInit;

use super::{invalid, parse, reply::Reply, session_update::Session, ApplicationEvent};
use crate::{
    conversation::Error,
    grpc::wire::{self, converse_client_message::Msg as Command},
    rtc::ControlCommand,
};

/// Decodes the PondSocket command `name`; RTC negotiation and browser events
/// are accepted only on a `media` channel.
pub(in crate::rtc) fn browser_command(
    name: &str,
    payload: Value,
    media: bool,
) -> Result<ControlCommand, Error> {
    if !payload.is_object() {
        return Err(invalid("Expected an object payload"));
    }
    match name {
        "rtc.offer" if media => {
            let body: BrowserOffer = parse(payload)?;
            let offer = body.offer.unwrap_or(Description {
                kind: body.kind,
                sdp: body.sdp,
            });
            Ok(ControlCommand::Offer(wire::RtcControlOffer {
                offer: Some(wire::RtcSessionDescription {
                    r#type: if offer.kind.is_empty() {
                        "offer".into()
                    } else {
                        offer.kind
                    },
                    sdp: offer.sdp,
                }),
                restart: body.restart,
                generation: body.generation,
            }))
        }
        "rtc.ice_candidate" if media => {
            let body: Candidate = parse(payload)?;
            let candidate = match body.candidate {
                None => None,
                Some(CandidateBody::String(candidate)) if candidate.is_empty() => None,
                Some(CandidateBody::String(candidate)) => Some(RTCIceCandidateInit {
                    candidate,
                    sdp_mid: body.sdp_mid,
                    sdp_mline_index: body.sdp_m_line_index,
                    ..Default::default()
                }),
                Some(CandidateBody::Object(candidate)) if candidate.candidate.is_empty() => None,
                Some(CandidateBody::Object(candidate)) => Some(candidate),
            };
            Ok(ControlCommand::Candidate {
                candidate,
                generation: body.generation,
            })
        }
        "rtc.close" if media => {
            let body: Close = parse(payload)?;
            Ok(ControlCommand::Close(body.reason))
        }
        "client.event" if media => {
            let body: ApplicationEvent = parse(payload)?;
            Ok(ControlCommand::ToBrowser(body))
        }
        _ => conversation_command(name, payload, media).map(ControlCommand::Conversation),
    }
}

fn conversation_command(name: &str, payload: Value, media: bool) -> Result<Command, Error> {
    match name {
        "session.update" => Ok(Command::SessionUpdate(Session::decode(payload)?.into())),
        "input_audio_buffer.append" if !media => {
            let body: Audio = parse(payload)?;
            let pcm16 = STANDARD
                .decode(body.audio)
                .map_err(|_| invalid("Invalid base64 audio"))?;
            Ok(Command::AudioAppend(wire::ConversationAudioAppend {
                pcm16,
                sample_rate: body.sample_rate,
            }))
        }
        "response.start" => {
            let body = Reply::new(&payload);
            Ok(Command::ResponseStart(wire::ConversationResponseStart {
                generation_id: body.generation_id()?,
                supersedes_generation_id: body.supersedes_generation_id()?,
                allow_interruptions: body.allow_interruptions()?,
                output: body.output()?,
            }))
        }
        "response.delta" => {
            let body = Reply::new(&payload);
            Ok(Command::ResponseDelta(wire::ConversationResponseDelta {
                generation_id: body.generation_id()?,
                delta: body.text(["delta", "text"])?,
                allow_interruptions: body.allow_interruptions()?,
            }))
        }
        "response.commit" => Ok(Command::ResponseCommit(wire::ConversationResponseCommit {
            generation_id: Reply::new(&payload).generation_id()?,
        })),
        "response.cancel" => Ok(Command::ResponseCancel(wire::ConversationResponseCancel {
            generation_id: Reply::new(&payload).generation_id()?,
        })),
        "response.replace_text" => {
            let body = Reply::new(&payload);
            Ok(Command::ResponseReplaceText(
                wire::ConversationResponseReplaceText {
                    text: body.text(["text", "delta"])?,
                    allow_interruptions: body.allow_interruptions()?,
                },
            ))
        }
        _ => Err(invalid("Unknown conversation command")),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BrowserOffer {
    offer: Option<Description>,
    #[serde(rename = "type", alias = "sdpType", alias = "sdp_type")]
    kind: String,
    sdp: String,
    restart: bool,
    generation: Option<u64>,
}
#[derive(Deserialize, Default)]
#[serde(default)]
struct Description {
    #[serde(rename = "type", alias = "sdpType", alias = "sdp_type")]
    kind: String,
    sdp: String,
}

#[derive(Deserialize)]
struct Candidate {
    candidate: Option<CandidateBody>,
    generation: Option<u64>,
    #[serde(rename = "sdpMid", alias = "sdp_mid")]
    sdp_mid: Option<String>,
    #[serde(rename = "sdpMLineIndex", alias = "sdp_m_line_index")]
    sdp_m_line_index: Option<u16>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum CandidateBody {
    String(String),
    Object(RTCIceCandidateInit),
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Close {
    reason: String,
}

#[derive(Deserialize)]
struct Audio {
    audio: String,
    #[serde(default)]
    sample_rate: u32,
}
