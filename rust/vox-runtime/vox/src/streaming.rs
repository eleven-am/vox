use std::{future::Future, pin::Pin, sync::Arc, time::Instant};

use opus::{Channels, Decoder};
use serde::Serialize;
use vox_stt::{
    LiveEvent, LiveFormat, LiveInput, LiveOutput, LiveSession, PartialCadence, RecordingFormat,
    StreamingOptions,
};

use crate::{
    annotation::Entity,
    speech::{
        self,
        timestamps::{Segment, Word},
        TranscriptParts,
    },
    speech_context, Vox,
};

#[derive(Default, serde::Deserialize)]
#[serde(default)]
pub(crate) struct Config {
    pub sample_rate: u32,
    pub model: String,
    pub language: String,
    pub temperature: f32,
    pub partials: bool,
    pub partial_window_ms: u32,
    pub partial_stride_ms: u32,
    pub include_word_timestamps: bool,
    pub speech_context: bool,
}

impl Config {
    pub(crate) fn pcm_rate(&self) -> u32 {
        if self.sample_rate == 0 {
            vox_stt::SAMPLE_RATE
        } else {
            self.sample_rate
        }
    }

    pub fn open(self, vox: &Arc<Vox>) -> Result<(Input, Output), speech::Error> {
        vox.validate_recognition(&self.model, self.temperature)?;
        let partials = self
            .partials
            .then(|| {
                PartialCadence::from_milliseconds(self.partial_window_ms, self.partial_stride_ms)
            })
            .transpose()
            .map_err(|_| {
                speech::Error::Invalid("Partial window and stride must be 250–10000 ms")
            })?;
        let rate = self.pcm_rate();
        let LiveSession { input, output } = vox.stt.open_streaming(
            LiveFormat {
                sample_rate: rate,
                channels: 1,
            },
            StreamingOptions {
                word_timestamps: self.include_word_timestamps,
                capture_context: self.speech_context && vox.speech_context.is_some(),
                partials,
            },
        )?;
        Ok((
            Input {
                input,
                rate,
                opus: None,
            },
            Output {
                output,
                vox: vox.clone(),
                language: if self.language.is_empty() {
                    "en".into()
                } else {
                    self.language
                },
                turn: Turn::new(self.include_word_timestamps),
                capture_context: self.speech_context,
                partial: PartialText::default(),
                finalizing: None,
            },
        ))
    }
}

pub(crate) struct Input {
    input: LiveInput,
    rate: u32,
    opus: Option<OpusInput>,
}

impl Input {
    pub async fn encoded(&mut self, data: &[u8], hint: &str) -> Result<(), speech::Error> {
        let format = if hint.trim().is_empty() {
            None
        } else {
            Some(
                RecordingFormat::from_hint(hint)
                    .ok_or(speech::Error::Invalid("Unsupported encoded audio format"))?,
            )
        };
        self.input
            .send_encoded(data, format)
            .await
            .map_err(Into::into)
    }

    pub async fn pcm(&mut self, data: &[u8], rate: u32) -> Result<(), speech::Error> {
        let rate = validate_pcm_frame(self.rate, rate, data.len())?;
        let packet_bytes = (rate as usize / 5) * 2;
        for bytes in data.chunks(packet_bytes) {
            let samples: Vec<_> = bytes
                .chunks_exact(2)
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            self.input.send_pcm16_at_rate(&samples, rate).await?;
        }
        Ok(())
    }

    pub async fn opus(
        &mut self,
        data: &[u8],
        source_rate: u32,
        channels: u32,
    ) -> Result<(), speech::Error> {
        let source_rate = if source_rate == 0 {
            48_000
        } else {
            source_rate
        };
        let channels = if channels == 0 { 1 } else { channels };
        if data.is_empty()
            || data.len() > 1275
            || !matches!(source_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000)
            || !matches!(channels, 1 | 2)
        {
            return Err(speech::Error::Invalid(
                "Invalid Opus packet or configuration",
            ));
        }
        if self.opus.is_none() {
            self.opus = Some(OpusInput::new(source_rate, channels)?);
        }
        let opus = self.opus.as_mut().unwrap();
        if (opus.source_rate, opus.channels) != (source_rate, channels) {
            return Err(speech::Error::Invalid("Opus stream format changed"));
        }
        let samples = opus.decode(data)?;
        self.input
            .send_pcm16_at_rate(&samples, vox_stt::SAMPLE_RATE)
            .await?;
        Ok(())
    }

    pub async fn finish(self) -> Result<(), speech::Error> {
        self.input.finish().await.map_err(Into::into)
    }
}

pub(crate) fn validate_pcm_frame(
    configured_rate: u32,
    frame_rate: u32,
    bytes: usize,
) -> Result<u32, speech::Error> {
    let rate = if frame_rate == 0 {
        configured_rate
    } else {
        frame_rate
    };
    if bytes == 0 {
        return Ok(configured_rate);
    }
    if !(8_000..=48_000).contains(&rate) || bytes % 2 != 0 || bytes > rate as usize * 4 {
        return Err(speech::Error::Invalid(
            "Expected complete PCM16 frames at 8–48 kHz, at most two seconds per message",
        ));
    }
    Ok(rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus::{Application, Encoder};

    #[test]
    fn rolling_partials_emit_only_new_words_and_reset_for_new_speech() {
        let mut partial = PartialText::default();
        assert_eq!(
            partial.update(1, "some coffee").unwrap().text,
            "some coffee"
        );
        assert!(partial.update(1, "Some coffee.").is_none());
        let next = partial.update(1, "coffee is ready").unwrap();
        assert_eq!(next.text, "is ready");
        assert_eq!(next.word_offset, 1);
        assert_eq!(partial.update(2, "is ready").unwrap().text, "is ready");
        assert_eq!(
            partial.update(2, "Well is ready to go").unwrap().text,
            "to go"
        );
    }

    #[test]
    fn opus_packets_decode_directly_at_the_recognition_rate() {
        let mut encoder = Encoder::new(48_000, Channels::Stereo, Application::Voip).unwrap();
        let stereo: Vec<_> = (0..960)
            .flat_map(|sample| {
                let value = (6000.0 * (sample as f32 * 0.1).sin()) as i16;
                [value, value]
            })
            .collect();
        let frame = encoder.encode_vec(&stereo, 1275).unwrap();
        let mut decoder = OpusInput::new(48_000, 2).unwrap();
        let decoded = decoder.decode(&frame).unwrap();
        assert_eq!(decoded.len(), 320);
        assert!(decoded.iter().any(|sample| *sample != 0));
    }
}

struct OpusInput {
    decoder: Decoder,
    source_rate: u32,
    channels: u32,
    samples: Vec<i16>,
}

impl OpusInput {
    fn new(source_rate: u32, channels: u32) -> Result<Self, speech::Error> {
        let decoder = Decoder::new(vox_stt::SAMPLE_RATE, Channels::Mono)
            .map_err(|_| speech::Error::Internal)?;
        let samples = vec![0; vox_stt::SAMPLE_RATE as usize * 120 / 1000];
        Ok(Self {
            decoder,
            source_rate,
            channels,
            samples,
        })
    }

    fn decode(&mut self, data: &[u8]) -> Result<&[i16], speech::Error> {
        let count = self
            .decoder
            .decode(data, &mut self.samples, false)
            .map_err(|_| speech::Error::Invalid("Invalid Opus audio"))?;
        Ok(&self.samples[..count])
    }
}

pub(crate) struct Output {
    output: LiveOutput,
    vox: Arc<Vox>,
    language: String,
    turn: Turn,
    capture_context: bool,
    partial: PartialText,
    finalizing: Option<Pin<Box<dyn Future<Output = Transcript> + Send>>>,
}

struct Turn {
    parts: TranscriptParts,
    speech_stopped_at: Option<Instant>,
    context: Option<speech_context::Pending>,
    word_timestamps: bool,
}

#[derive(Default)]
struct PartialText {
    speech_start: Option<u64>,
    previous: Vec<String>,
}

struct PartialDelta {
    text: String,
    word_offset: usize,
}

impl PartialText {
    fn update(&mut self, speech_start: u64, text: &str) -> Option<PartialDelta> {
        if self.speech_start != Some(speech_start) {
            self.speech_start = Some(speech_start);
            self.previous.clear();
        }
        let words: Vec<_> = text.split_whitespace().collect();
        let keys: Vec<_> = words
            .iter()
            .map(|word| {
                word.trim_matches(|character: char| character.is_ascii_punctuation())
                    .to_lowercase()
            })
            .collect();
        if keys == self.previous {
            return None;
        }
        let overlap = self.repeated_prefix(&keys, 1).or_else(|| {
            (1..keys.len()).find_map(|start| {
                self.repeated_prefix(&keys[start..], 2)
                    .map(|length| start + length)
            })
        });
        let offset = overlap.unwrap_or(0);
        self.previous = keys;
        (offset < words.len()).then(|| PartialDelta {
            text: words[offset..].join(" "),
            word_offset: offset,
        })
    }

    fn repeated_prefix(&self, keys: &[String], minimum: usize) -> Option<usize> {
        (minimum..=self.previous.len().min(keys.len()))
            .rev()
            .find(|count| self.previous[self.previous.len() - *count..] == keys[..*count])
    }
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

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum Event {
    Ready,
    SpeechStarted { timestamp_ms: u32 },
    SpeechStopped { timestamp_ms: u32 },
    Transcript(Transcript),
    Error { message: &'static str },
    Done,
}

#[derive(Serialize)]
pub(crate) struct Transcript {
    pub text: String,
    pub is_partial: bool,
    pub start_ms: u32,
    pub end_ms: u32,
    pub audio_duration_ms: u32,
    pub processing_duration_ms: u32,
    pub model: &'static str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<Word>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<StreamSegment>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<Entity>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub topics: Vec<String>,
    #[serde(
        serialize_with = "serialize_context",
        skip_serializing_if = "Option::is_none"
    )]
    pub speech_context: Option<prost_types::Struct>,
}

#[derive(Serialize)]
pub(crate) struct StreamSegment {
    #[serde(flatten)]
    pub timing: Segment,
    language: Option<String>,
    confidence: Option<f32>,
}

impl StreamSegment {
    fn new(timing: Segment, language: Option<&str>) -> Self {
        Self {
            timing,
            language: language.map(str::to_owned),
            confidence: None,
        }
    }
}

fn serialize_context<S: serde::Serializer>(
    context: &Option<prost_types::Struct>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    context
        .clone()
        .map(crate::grpc::struct_json)
        .serialize(serializer)
}

impl Output {
    pub async fn next(&mut self) -> Result<Option<Event>, speech::Error> {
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
