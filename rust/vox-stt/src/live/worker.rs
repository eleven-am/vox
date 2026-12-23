//! The session worker: feeds packets through segmentation on the blocking
//! pool, drives the turn and its decodes, and publishes events.

use tokio::sync::{mpsc, watch};

use super::{
    audio::LiveAudio,
    decoded::Decoded,
    decoder::LiveDecoder,
    events::{emit, EvidenceRequest, LiveEvent},
    evidence::EvidenceScan,
    io::Input,
    mode::LiveMode,
    segmenter::{Segmenter, SegmenterEvent},
    silero::Silero,
    turn::LiveTurn,
};
use crate::{scheduler::Admission, Error, Result};

/// Runs a session until its input ends, it fails, or the scheduler closes.
pub(super) async fn run(
    admission: Admission,
    audio: LiveAudio,
    silero: Silero,
    frames: mpsc::Receiver<Input>,
    transcripts: mpsc::Sender<LiveEvent>,
    mode: LiveMode,
    evidence: watch::Receiver<Option<EvidenceRequest>>,
) -> Result<()> {
    let mut closed = admission.closed();
    tokio::select! {
        biased;
        result = run_live(
            admission,
            audio,
            silero,
            frames,
            transcripts,
            mode,
            evidence,
        ) => result,
        _ = closed.wait_for(|closed| *closed) => Err(Error::Closed),
    }
}

async fn run_live(
    admission: Admission,
    audio: LiveAudio,
    silero: Silero,
    mut frames: mpsc::Receiver<Input>,
    transcripts: mpsc::Sender<LiveEvent>,
    mode: LiveMode,
    mut evidence: watch::Receiver<Option<EvidenceRequest>>,
) -> Result<()> {
    let slot = admission.hold_slot();
    let mut processor = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let segmenter = silero.segmenter(mode)?;
        Ok::<_, Error>(LiveProcessor { audio, segmenter })
    })
    .await
    .map_err(live_cpu_error)??;
    let cpu_slot = admission.hold_slot();
    let mut decoder = LiveDecoder::new(admission);
    let mut turn = LiveTurn::new(processor.segmenter.mode());
    loop {
        let frame = tokio::select! {
            biased;
            Ok(()) = evidence.changed() => {
                let active = *evidence.borrow();
                decoder.discard_revoked_evidence(active);
                turn.start_candidate(&mut decoder);
                continue;
            }
            result = decoder.completed() => {
                let result = match result {
                    Err(error) if error.is_utterance_scoped() => {
                        turn.discard_utterance(&transcripts).await?;
                        processor.segmenter.discard_utterance();
                        continue;
                    }
                    result => result?,
                };
                if let Some(mut decoded) = result {
                    let active = *evidence.borrow();
                    if let Some(event) = decoded.take_interruption_evidence(active) {
                        emit(&transcripts, event).await?;
                    }
                    match decoded {
                        Decoded::Final(window) => turn.accept_decode(window),
                        Decoded::Partial { segment, speech_start, processing_ms } if frames.is_empty()
                            && processor.segmenter.speech_start() == Some(speech_start) => {
                                let _ = transcripts.try_send(LiveEvent::StreamPartial { segment, speech_start, processing_ms });
                            },
                        _ => (),
                    }
                }
                turn.start_candidate(&mut decoder);
                continue;
            }
            frame = frames.recv() => frame.ok_or(Error::Cancelled)?,
        };
        let end = matches!(frame, Input::End);
        let request = if decoder.is_running() {
            None
        } else {
            *evidence.borrow()
        };
        let slot = cpu_slot.clone();
        let mut processed = tokio::task::spawn_blocking(move || {
            let _slot = slot;
            processor.accept(frame, request)
        })
        .await
        .map_err(live_cpu_error)??;
        processor = processed.processor;
        let backlog_drained = !end && frames.is_empty();
        processor.segmenter.release_after_packet(
            backlog_drained,
            turn.recognized_pause(),
            &mut processed.events,
        )?;
        let preview_eligible = backlog_drained && stays_open_for_preview(&processed.events);
        apply_events(
            processed.events,
            &mut turn,
            &mut decoder,
            &mut processor.segmenter,
            &transcripts,
        )
        .await?;
        if preview_eligible && frames.is_empty() {
            turn.preview_open_pause(&processor.segmenter, &transcripts);
        }
        if end {
            return Ok(());
        }
        turn.start_candidate(&mut decoder);
        if let Some((scan, samples)) = processed
            .evidence
            .filter(|(scan, _)| !decoder.is_running() && *evidence.borrow() == Some(scan.request))
        {
            processor.segmenter.record_evidence(scan);
            decoder.start_evidence(scan, samples);
        } else if backlog_drained && !decoder.is_running() {
            if let Some((span, samples)) = processor.segmenter.partial_audio() {
                decoder.start_partial(span, samples);
            }
        }
    }
}

/// Applies one packet's segmenter events to the turn, in order.
///
/// An utterance-scoped decode failure discards the utterance. When the
/// failing event ended or committed the turn, the segmenter has already
/// closed it and the packet's later events belong to what follows, so they
/// are still applied. Otherwise the utterance is still open: the segmenter
/// forgets it, and the rest of the packet, which describes the audio it
/// forgot, is dropped.
async fn apply_events(
    events: Vec<SegmenterEvent>,
    turn: &mut LiveTurn,
    decoder: &mut LiveDecoder,
    segmenter: &mut Segmenter,
    transcripts: &mpsc::Sender<LiveEvent>,
) -> Result<()> {
    for event in events {
        let closes_turn = matches!(event, SegmenterEvent::Ended | SegmenterEvent::Committed);
        let result = match event {
            SegmenterEvent::Candidate(window) => {
                turn.set_candidate(window, decoder);
                Ok(())
            }
            SegmenterEvent::Resumed => {
                turn.resume(decoder);
                Ok(())
            }
            SegmenterEvent::Rollover(window) => turn.rollover(window, decoder, transcripts).await,
            SegmenterEvent::RetainPaused => turn.retain_paused(decoder, transcripts).await,
            SegmenterEvent::Ended => turn.finish(decoder, transcripts).await,
            SegmenterEvent::Committed => turn.commit_ready(decoder, transcripts).await,
            SegmenterEvent::Notify(event) => emit(transcripts, event).await,
        };
        if result.as_ref().is_err_and(Error::is_utterance_scoped) {
            turn.discard_utterance(transcripts).await?;
            if closes_turn {
                continue;
            }
            segmenter.discard_utterance();
            return Ok(());
        }
        result?;
    }
    Ok(())
}

fn stays_open_for_preview(events: &[SegmenterEvent]) -> bool {
    !events.iter().any(|event| {
        matches!(
            event,
            SegmenterEvent::Committed
                | SegmenterEvent::Ended
                | SegmenterEvent::Resumed
                | SegmenterEvent::Rollover(_)
                | SegmenterEvent::RetainPaused
        )
    })
}

fn live_cpu_error(error: tokio::task::JoinError) -> Error {
    Error::Model(format!("live audio processing failed: {error}"))
}

struct LiveProcessor {
    audio: LiveAudio,
    segmenter: Segmenter,
}

struct ProcessedInput {
    processor: LiveProcessor,
    events: Vec<SegmenterEvent>,
    evidence: Option<(EvidenceScan, Vec<f32>)>,
}

impl LiveProcessor {
    fn accept(mut self, packet: Input, request: Option<EvidenceRequest>) -> Result<ProcessedInput> {
        let end = matches!(packet, Input::End);
        let samples = self.audio.accept(packet)?;
        let events = self.segmenter.accept(samples, end)?;
        let evidence = request.and_then(|request| self.segmenter.evidence_audio(request));
        Ok(ProcessedInput {
            processor: self,
            events,
            evidence,
        })
    }
}

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;
