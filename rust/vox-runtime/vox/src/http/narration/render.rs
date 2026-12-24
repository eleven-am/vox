//! Narrating text chunk by chunk and reporting progress.

use std::time::Instant;

use tokio::{sync::mpsc, time::timeout};
use vox_tts::Event as SynthesisEvent;

use super::{
    encoding::{stream_mp3, Audio, Opus},
    protocol::{emit, Event, Format, Frame},
    OUTPUT_RATE, OUTPUT_TIMEOUT,
};
use crate::{http::output, speech::Error, synthesis::NarrationVoice};

/// The text to narrate with its voice, encoding and chunk length.
pub(super) struct Narration<'a> {
    /// The resolved voice.
    pub(super) voice: NarrationVoice<'a>,
    /// The audio encoding.
    pub(super) format: Format,
    /// The whole text.
    pub(super) text: &'a str,
    /// The chunk length in characters.
    pub(super) chunk_chars: usize,
}

struct NarrationSize {
    chunks: usize,
    chars: usize,
}

impl Narration<'_> {
    /// Narrates the text chunk by chunk into `frames`: `audio_start`, the
    /// encoded audio, `progress` after each chunk and `done` at the end.
    /// Fails when synthesis stalls or misbehaves or the client has gone.
    pub(super) async fn render(self, frames: mpsc::Sender<Frame>) -> Result<(), Error> {
        let format = self.format;
        let size = vox_tts::narration_chunks(self.text, self.chunk_chars).fold(
            NarrationSize {
                chunks: 0,
                chars: 0,
            },
            |size, chunk| NarrationSize {
                chunks: size.chunks + 1,
                chars: size.chars + chunk.chars().count(),
            },
        );
        let started = Instant::now();
        let total_samples = match format {
            Format::Pcm16 => self.synthesize(&frames, Audio::Pcm, &size).await?,
            Format::Opus => {
                self.synthesize(&frames, Audio::Opus(Box::new(Opus::new()?)), &size)
                    .await?
            }
            Format::Mp3 => {
                let (pcm, receiver) = mpsc::channel(4);
                let drain = stream_mp3(&frames, receiver);
                let synthesis = self.synthesize(&frames, Audio::Mp3(pcm), &size);
                tokio::try_join!(synthesis, drain)?.0
            }
        };
        emit(
            &frames,
            Frame::Event(Event::Done {
                response_format: format,
                audio_duration_ms: total_samples * 1000 / u64::from(OUTPUT_RATE),
                processing_ms: started.elapsed().as_millis() as u64,
                text_length: size.chars,
            }),
        )
        .await
    }

    async fn synthesize(
        &self,
        frames: &mpsc::Sender<Frame>,
        mut audio: Audio,
        size: &NarrationSize,
    ) -> Result<u64, Error> {
        let mut completed_chars = 0;
        let mut total_samples = 0;
        for (index, chunk) in vox_tts::narration_chunks(self.text, self.chunk_chars).enumerate() {
            let mut synthesis = self.voice.synthesize(chunk.into())?;
            let mut chunk_samples = 0;
            loop {
                match timeout(OUTPUT_TIMEOUT, synthesis.next_event())
                    .await
                    .map_err(|_| Error::Unavailable)??
                {
                    Some(SynthesisEvent::Audio(pcm))
                        if pcm.sample_rate == OUTPUT_RATE && !pcm.samples.is_empty() =>
                    {
                        if total_samples == 0 {
                            emit(
                                frames,
                                Frame::Event(Event::AudioStart {
                                    sample_rate: OUTPUT_RATE,
                                    response_format: self.format,
                                }),
                            )
                            .await?;
                        }
                        let samples = pcm.samples.len() as u64;
                        let pcm = output::pcm16_samples(pcm.samples)?;
                        audio.write(pcm, frames).await?;
                        chunk_samples += samples;
                        total_samples += samples;
                    }
                    Some(SynthesisEvent::Completed { samples })
                        if samples > 0 && samples == chunk_samples =>
                    {
                        if timeout(OUTPUT_TIMEOUT, synthesis.next_event())
                            .await
                            .map_err(|_| Error::Unavailable)??
                            .is_some()
                        {
                            return Err(Error::Internal);
                        }
                        break;
                    }
                    Some(SynthesisEvent::SpanStarted { .. } | SynthesisEvent::SpanSized { .. }) => {
                        ()
                    }
                    _ => return Err(Error::Internal),
                }
            }
            completed_chars += chunk.chars().count();
            emit(
                frames,
                Frame::Event(Event::Progress {
                    completed_chars,
                    total_chars: size.chars,
                    chunks_completed: index + 1,
                    chunks_total: size.chunks,
                }),
            )
            .await?;
        }
        audio.finish(frames).await?;
        Ok(total_samples)
    }
}
