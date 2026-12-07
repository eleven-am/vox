use std::time::Duration;

use sherpa_onnx::LinearResampler;
use tokio::{sync::mpsc, task::JoinHandle, time::Instant};
use vox_stt::EvidenceRequest;
use vox_tts::{Event, Kokoro, Pcm, Synthesis, TextInput, Tts};

use super::settings::Settings;
use crate::grpc::wire::{ConversationAudioDelta, ConversationResponseOutput};

pub(super) const EVIDENCE_DEADLINE: Duration = Duration::from_millis(1000);

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Identity {
    pub response: String,
    pub generation: String,
}

pub(super) struct Candidate {
    pub evidence: EvidenceRequest,
    pub deadline: Instant,
    pub held: bool,
    pub end_sample: Option<u64>,
}

pub(super) struct Response {
    pub id: Identity,
    pub output: ConversationResponseOutput,
    pub interruptible: bool,
    pub candidate: Option<Candidate>,
    text: Option<mpsc::Sender<String>>,
    worker: JoinHandle<()>,
    generated: String,
    sequence: u32,
    audio_rate: u32,
    synthesis_rate: u32,
    resampler: Option<LinearResampler>,
    pub next_audio: Instant,
    pub synthesis_done: bool,
}

pub(super) enum Output {
    Audio(Pcm),
    Done,
    Failed(String),
}

pub(super) struct ResponseEvent {
    pub id: Identity,
    pub output: Output,
}

impl Response {
    pub fn start(
        tts: &Tts<Kokoro>,
        settings: &Settings,
        generation: String,
        output: Option<ConversationResponseOutput>,
        interruptible: bool,
        sink: mpsc::Sender<ResponseEvent>,
    ) -> vox_tts::Result<Self> {
        let capabilities = tts.capabilities();
        let output = settings
            .output(output, capabilities)
            .map_err(vox_tts::Error::Invalid)?;
        let synthesis_rate = capabilities.sample_rate;
        let resampler = if synthesis_rate == settings.sample_rate {
            None
        } else {
            Some(
                LinearResampler::create(synthesis_rate as i32, settings.sample_rate as i32)
                    .ok_or_else(|| {
                        vox_tts::Error::Model("could not initialize reply resampler".into())
                    })?,
            )
        };
        let (text_input, synthesis) = tts.open(output.request)?;
        let id = Identity {
            response: uuid::Uuid::new_v4().to_string(),
            generation,
        };
        let (text, commands) = mpsc::channel(16);
        let worker = tokio::spawn(pump_response(
            id.clone(),
            text_input,
            synthesis,
            commands,
            sink,
        ));
        Ok(Self {
            id,
            output: output.effective,
            interruptible,
            candidate: None,
            text: Some(text),
            worker,
            generated: String::new(),
            sequence: 0,
            audio_rate: settings.sample_rate,
            synthesis_rate,
            resampler,
            next_audio: Instant::now(),
            synthesis_done: false,
        })
    }

    pub fn delta(&mut self, text: String) -> Result<(), &'static str> {
        if self.is_committed() || text.is_empty() || text.len() > 4096 {
            return Err("expected a nonempty response delta of at most 4 KiB before commit");
        }
        if self.generated.len() + text.len() > 65536 {
            return Err("response text limit exceeded");
        }
        self.text
            .as_ref()
            .ok_or("response input is closed")?
            .try_send(text.clone())
            .map_err(|_| "response input is busy or closed")?;
        self.generated.push_str(&text);
        Ok(())
    }

    pub fn commit(&mut self) -> bool {
        self.text.take().is_some()
    }

    pub fn is_committed(&self) -> bool {
        self.text.is_none()
    }

    pub fn begin_candidate(&mut self, request: EvidenceRequest) -> bool {
        if self.candidate.is_some() || !self.interruptible {
            return false;
        }
        self.candidate = Some(Candidate {
            evidence: request,
            deadline: Instant::now() + EVIDENCE_DEADLINE,
            held: true,
            end_sample: None,
        });
        true
    }

    pub fn has_evidence(&self, text: &str) -> bool {
        strong_non_echo(text, &self.generated)
    }

    pub fn has_early_evidence(&self, text: &str) -> bool {
        early_non_echo(text, &self.generated)
    }

    pub fn take_generated_text(&mut self) -> String {
        std::mem::take(&mut self.generated)
    }

    pub fn release(&mut self) {
        if let Some(candidate) = &mut self.candidate {
            candidate.held = false;
        }
    }

    pub fn encode_audio(
        &mut self,
        pcm: Pcm,
    ) -> Result<Option<ConversationAudioDelta>, &'static str> {
        if pcm.sample_rate != self.synthesis_rate {
            return Err("unexpected synthesis sample rate");
        }
        let samples = if let Some(resampler) = &self.resampler {
            resampler.resample(&pcm.samples, false)
        } else {
            pcm.samples
        };
        self.encode_samples(samples)
    }

    pub fn flush_audio(&mut self) -> Result<Option<ConversationAudioDelta>, &'static str> {
        let samples = self
            .resampler
            .take()
            .map(|resampler| resampler.resample(&[], true))
            .unwrap_or_default();
        self.encode_samples(samples)
    }

    fn encode_samples(
        &mut self,
        samples: Vec<f32>,
    ) -> Result<Option<ConversationAudioDelta>, &'static str> {
        let duration = Duration::from_secs_f64(samples.len() as f64 / f64::from(self.audio_rate));
        let audio: Vec<_> = samples
            .into_iter()
            .flat_map(|sample| {
                ((sample.clamp(-1.0, 32767.0 / 32768.0) * 32768.0).round() as i16).to_le_bytes()
            })
            .collect();
        if audio.is_empty() {
            return Ok(None);
        }
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or("response audio sequence exhausted")?;
        self.next_audio = Instant::now() + duration;
        Ok(Some(ConversationAudioDelta {
            audio,
            sample_rate: self.audio_rate,
            response_id: self.id.response.clone(),
            sequence: self.sequence,
        }))
    }
}

impl Drop for Response {
    fn drop(&mut self) {
        self.worker.abort();
    }
}

pub(super) fn strong_non_echo(text: &str, generated: &str) -> bool {
    let words = words(text);
    if matches!(words.as_slice(), [first, second] if matches!(
        (first.as_str(), second.as_str()),
        ("uh", "huh") | ("mm", "hmm") | ("uh", "uh") | ("oh", "okay") | ("okay", "okay")
    )) {
        return false;
    }
    if words.len() == 1 {
        return matches!(
            words[0].as_str(),
            "stop" | "wait" | "no" | "cancel" | "hold"
        ) && !generated_words(generated).any(|word| word == words[0]);
    }
    if words.len() < 2 {
        return false;
    }
    let assistant = generated_words(generated).collect::<Vec<_>>();
    !assistant.windows(words.len()).any(|part| part == words)
        && words.iter().filter(|word| assistant.contains(word)).count() * 4 < words.len() * 3
}

fn early_non_echo(text: &str, generated: &str) -> bool {
    let count = generated_words(text).take(3).count();
    count != 2 && strong_non_echo(text, generated)
}

fn words(text: &str) -> Vec<String> {
    generated_words(text).collect()
}

fn generated_words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
}

async fn pump_response(
    id: Identity,
    text: TextInput,
    mut synthesis: Synthesis,
    mut commands: mpsc::Receiver<String>,
    sink: mpsc::Sender<ResponseEvent>,
) {
    let feed = async move {
        let mut text = text;
        while let Some(delta) = commands.recv().await {
            text.send(&delta).await?;
        }
        text.finish().await
    };
    let drain = async {
        while let Some(event) = synthesis.next_event().await? {
            match event {
                Event::Audio(pcm) => {
                    if pcm.sample_rate == 0 {
                        return Err(vox_tts::Error::Model(
                            "invalid synthesis sample rate".into(),
                        ));
                    }
                    for samples in pcm.samples.chunks((pcm.sample_rate / 50).max(1) as usize) {
                        let frame = Pcm {
                            samples: samples.to_vec(),
                            sample_rate: pcm.sample_rate,
                        };
                        sink.send(ResponseEvent {
                            id: id.clone(),
                            output: Output::Audio(frame),
                        })
                        .await
                        .map_err(|_| vox_tts::Error::Cancelled)?;
                    }
                }
                Event::Completed { .. } => return Ok(()),
            }
        }
        Err(vox_tts::Error::Closed)
    };
    let output = match tokio::try_join!(feed, drain) {
        Ok(_) => Output::Done,
        Err(error) => Output::Failed(error.to_string()),
    };
    let _ = sink.send(ResponseEvent { id, output }).await;
}

#[cfg(test)]
mod tests {
    use super::{early_non_echo, strong_non_echo};

    #[test]
    fn cancellation_evidence_rejects_echo_and_backchannels() {
        assert!(!strong_non_echo("", "I am speaking"));
        assert!(!strong_non_echo("yeah", "I am speaking"));
        assert!(!strong_non_echo("pizza", "I am speaking"));
        assert!(!strong_non_echo("I am speaking", "I am speaking now"));
        assert!(!strong_non_echo("stop", "next stop is Paris"));
        assert!(strong_non_echo("stop", "I am speaking"));
        assert!(strong_non_echo("something different", "I am speaking"));
    }

    #[test]
    fn short_interruptions_clear_only_with_enough_evidence() {
        let reply = "The ferry is approaching the shore";
        assert!(early_non_echo("Stop.", reply));
        assert!(!early_non_echo("uh huh", reply));
        assert!(!early_non_echo("getting there", reply));
        assert!(strong_non_echo("getting there", reply));
        assert!(!strong_non_echo("mm-hmm", reply));
        assert!(!early_non_echo("stop", "This is the next stop"));
    }
}
