//! Interruption evidence that the recogniser produces from the opening of a reply-overlapping utterance.

use crate::live_grpc::audio_clock::{audio_time, ms, FRAME};
use serde_json::json;
use std::time::Duration;
use tokio::time::{sleep_until, Instant};
use vox::Vox;
use vox_stt::{
    EvidenceRequest, EvidenceSource, LiveEvent, LiveFormat, LiveSession, SmartTurn, SAMPLE_RATE,
};

pub(crate) async fn isolated_opening_evidence(
    vox: &Vox,
    model: &SmartTurn,
    pcm: &[i16],
) -> vox_stt::Result<serde_json::Value> {
    let LiveSession {
        mut input,
        mut output,
    } = vox.stt.open_conversation(
        LiveFormat {
            sample_rate: SAMPLE_RATE,
            channels: 1,
        },
        model.clone(),
        vox_stt::ConversationOptions::default(),
    )?;
    let control = input.evidence_control();
    let start = Instant::now();
    let opening = &pcm[..pcm.len().min(2 * SAMPLE_RATE as usize)];
    let send = async {
        let mut sent = 0;
        for frame in opening.chunks(FRAME) {
            sent += frame.len();
            sleep_until(start + audio_time(sent)).await;
            input.send_pcm16(frame).await?;
        }
        Ok::<(), vox_stt::Error>(())
    };
    let inspect = async {
        let mut request = None;
        let mut onset_ms = None;
        let mut evidence = Vec::new();
        while let Ok(event) =
            tokio::time::timeout_at(start + Duration::from_millis(2800), output.next_event()).await
        {
            let Some(event) = event? else {
                break;
            };
            match event {
                LiveEvent::SpeechStarted { sample } if request.is_none() => {
                    let active = EvidenceRequest {
                        speech_start: sample,
                        candidate_id: 1,
                    };
                    request = Some(active);
                    onset_ms = Some(ms(start.elapsed()));
                    control.request(request);
                }
                LiveEvent::InterruptionEvidence {
                    request: active,
                    source: source @ (EvidenceSource::OpeningWindow | EvidenceSource::RetryWindow),
                    text,
                } if Some(active) == request => {
                    evidence.push(json!({"source": format!("{source:?}"), "received_ms": ms(start.elapsed()), "text": text}));
                }
                _ => (),
            }
        }
        Ok(
            json!({"speech_started_received_ms": onset_ms, "input_ms": ms(audio_time(opening.len())), "evidence": evidence}),
        )
    };
    let ((), evidence) = tokio::try_join!(send, inspect)?;
    Ok(evidence)
}
