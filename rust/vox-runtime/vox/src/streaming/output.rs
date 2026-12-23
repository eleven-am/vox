//! The events of a live stream: speech boundaries, partials, and final
//! transcripts enriched with annotation and speech context.

use std::{future::Future, pin::Pin, sync::Arc, time::Instant};

use vox_stt::{LiveEvent, LiveOutput};

use super::{
    events::{Event, StreamSegment, Transcript},
    partial::PartialText,
};
use crate::{
    speech::{self, timestamps::Segment, TranscriptParts},
    speech_context, Vox,
};

/// Turns recognizer events into stream events.
pub(crate) struct Output {
    output: LiveOutput,
    vox: Arc<Vox>,
    language: String,
    turn: Turn,
    capture_context: bool,
    partial: PartialText,
    finalizing: Option<Pin<Box<dyn Future<Output = Transcript> + Send>>>,
}

/// The final transcript of the utterance in progress.
struct Turn {
    parts: TranscriptParts,
    speech_stopped_at: Option<Instant>,
    context: Option<speech_context::Pending>,
    word_timestamps: bool,
}

impl Turn {
    fn new(word_timestamps: bool) -> Self {
        Self {
            parts: TranscriptParts::new(true, word_timestamps),
            speech_stopped_at: None,
            context: None,
            word_timestamps,
        }
    }

    fn take(&mut self) -> Self {
        std::mem::replace(self, Self::new(self.word_timestamps))
    }

    fn push(&mut self, segment: vox_stt::TranscriptSegment) -> Result<(), speech::Error> {
        let result = self.parts.push(segment);
        self.parts.check(result)
    }
}

impl Output {
    /// An output for `language` that adds word timings and speech context
    /// when requested.
    pub(super) fn new(
        output: LiveOutput,
        vox: Arc<Vox>,
        language: String,
        word_timestamps: bool,
        capture_context: bool,
    ) -> Self {
        Self {
            output,
            vox,
            language,
            turn: Turn::new(word_timestamps),
            capture_context,
            partial: PartialText::default(),
            finalizing: None,
        }
    }

    /// The next stream event, or `None` when the stream ended.
    pub(crate) async fn next(&mut self) -> Result<Option<Event>, speech::Error> {
        loop {
            if let Some(finalizing) = self.finalizing.as_mut() {
                let transcript = finalizing.await;
                self.finalizing = None;
                return Ok(Some(Event::Transcript(transcript)));
            }
            let Some(event) = self.output.next_event().await? else {
                return Ok(None);
            };
            let event = match event {
                LiveEvent::SpeechStarted { sample } => Event::SpeechStarted {
                    timestamp_ms: speech::sample_milliseconds(sample) as u32,
                },
                LiveEvent::SpeechStopped { sample } => {
                    self.turn.speech_stopped_at = Some(Instant::now());
                    Event::SpeechStopped {
                        timestamp_ms: speech::sample_milliseconds(sample) as u32,
                    }
                }
                LiveEvent::Transcript(segment) => {
                    self.turn.push(segment)?;
                    continue;
                }
                LiveEvent::StreamPartial {
                    segment,
                    speech_start,
                    processing_ms,
                } => {
                    let Some(delta) = self.partial.update(speech_start, &segment.text) else {
                        continue;
                    };
                    let start_ms = speech::sample_milliseconds(
                        segment.start_sample.saturating_sub(speech_start),
                    ) as u32;
                    let end_ms = speech::sample_milliseconds(
                        segment.end_sample.saturating_sub(speech_start),
                    ) as u32;
                    let audio_duration_ms = speech::sample_milliseconds(
                        segment.end_sample.saturating_sub(segment.start_sample),
                    ) as u32;
                    let mut segment = Segment::from_samples(segment, speech_start);
                    segment.text.clone_from(&delta.text);
                    segment
                        .words
                        .drain(..delta.word_offset.min(segment.words.len()));
                    Event::Transcript(Transcript {
                        text: delta.text,
                        is_partial: true,
                        start_ms,
                        end_ms,
                        audio_duration_ms,
                        processing_duration_ms: processing_ms,
                        model: speech::PARAKEET_MODEL,
                        words: segment.words.clone(),
                        segments: vec![StreamSegment::new(segment, Some(&self.language))],
                        entities: Vec::new(),
                        topics: Vec::new(),
                        speech_context: None,
                    })
                }
                LiveEvent::ContextAudio(audio) => {
                    if let Some(analyzer) = self.vox.speech_context.as_ref() {
                        self.turn.context = Some(analyzer.submit_live(Some(audio)));
                    }
                    continue;
                }
                LiveEvent::UtteranceCompleted { end_sample } => {
                    self.start_final(end_sample);
                    continue;
                }
                LiveEvent::UtteranceDiscarded => {
                    self.turn.take();
                    self.partial = PartialText::default();
                    Event::Error {
                        message: "Transcription of this turn failed. Please repeat your turn.",
                    }
                }
                _ => continue,
            };
            return Ok(Some(event));
        }
    }

    fn start_final(&mut self, end_sample: u64) {
        let deadline = tokio::time::Instant::now() + speech::LIVE_METADATA_BUDGET;
        let turn = self.turn.take();
        self.partial = PartialText::default();
        let Some(first) = turn.parts.segments.first() else {
            return;
        };
        let start = first.start_sample;
        let processing_duration_ms = turn.speech_stopped_at.map_or(0, |stopped| {
            u32::try_from(stopped.elapsed().as_millis()).unwrap_or(u32::MAX)
        });
        let segments: Vec<_> = turn
            .parts
            .segments
            .into_iter()
            .map(|segment| Segment::from_samples(segment, start))
            .collect();
        let words = segments
            .iter()
            .flat_map(|segment| segment.words.iter().cloned())
            .collect();
        let start_ms = speech::sample_milliseconds(start) as u32;
        let end_ms = speech::sample_milliseconds(end_sample) as u32;
        let transcript = Transcript {
            text: turn.parts.text,
            is_partial: false,
            start_ms,
            end_ms,
            audio_duration_ms: end_ms.saturating_sub(start_ms),
            processing_duration_ms,
            model: speech::PARAKEET_MODEL,
            words,
            segments: segments
                .into_iter()
                .map(|timing| StreamSegment::new(timing, Some(&self.language)))
                .collect(),
            entities: Vec::new(),
            topics: Vec::new(),
            speech_context: None,
        };
        let vox = self.vox.clone();
        let language = self.language.clone();
        self.finalizing = Some(Box::pin(enrich_final(
            vox,
            language,
            transcript,
            turn.context,
            self.capture_context,
            deadline,
        )));
    }
}

async fn enrich_final(
    vox: Arc<Vox>,
    language: String,
    mut transcript: Transcript,
    pending: Option<speech_context::Pending>,
    capture_context: bool,
    deadline: tokio::time::Instant,
) -> Transcript {
    let metadata = vox
        .live_metadata(
            &transcript.text,
            &language,
            pending,
            capture_context,
            deadline,
        )
        .await;
    transcript.entities = metadata.annotation.entities;
    transcript.topics = metadata.annotation.topics;
    transcript.speech_context = metadata.context;
    transcript
}
