use std::time::Duration;

use sherpa_onnx::LinearResampler;
use tokio::{sync::mpsc, task::JoinHandle, time::Instant};
use vox_stt::{EvidenceRequest, EvidenceSource};
use vox_tts::{Event, Pcm, Synthesis, TextInput};

use crate::grpc::wire::ConversationAudioDelta;
use crate::synthesis::{OpenedReply, ReplyOutput};

const EVIDENCE_DEADLINE: Duration = Duration::from_millis(1000);
const OPENING_RETRY_DEADLINE: Duration = Duration::from_millis(1200);
const SPEECH_EVIDENCE_DEADLINE: Duration = Duration::from_millis(2400);
const PLAYOUT_TIMER_GRACE: Duration = Duration::from_millis(5);

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Identity {
    pub response: String,
    pub generation: String,
}

pub(super) struct Candidate {
    hold_started: Instant,
    has_tentative_speech: bool,
    opening_word: Option<String>,
    evidence: EvidenceRequest,
    speech_started: Instant,
    speech_end: Option<u64>,
    held: bool,
}

impl Candidate {
    fn new(evidence: EvidenceRequest, now: Instant) -> Self {
        Self {
            hold_started: now,
            has_tentative_speech: false,
            opening_word: None,
            evidence,
            speech_started: now,
            speech_end: None,
            held: true,
        }
    }

    fn continue_speech(&mut self, sample: u64, now: Instant) -> Option<EvidenceRequest> {
        if !self.held {
            return None;
        }
        self.evidence.speech_start = sample;
        self.speech_started = now;
        self.speech_end = None;
        self.opening_word = None;
        Some(self.evidence)
    }

    pub fn deadline(&self) -> Option<Instant> {
        let duration = if self.has_tentative_speech {
            SPEECH_EVIDENCE_DEADLINE
        } else if self.speech_end.is_none() && self.opening_word.is_some() {
            OPENING_RETRY_DEADLINE
        } else {
            EVIDENCE_DEADLINE
        };
        self.held.then_some(self.hold_started + duration)
    }

    pub fn hold_age(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.hold_started)
    }

    fn observe_tentative_speech(&mut self, now: Instant) -> bool {
        if !self.accepts_tentative_speech(now) {
            return false;
        }
        self.has_tentative_speech = true;
        true
    }

    fn accepts_tentative_speech(&self, now: Instant) -> bool {
        self.speech_end.is_none() && self.deadline().is_some_and(|deadline| now < deadline)
    }

    fn observe_evidence(
        &mut self,
        source: EvidenceSource,
        heard: &[String],
        reference: &[String],
        now: Instant,
    ) -> EarlyEvidence {
        let evidence = classify_early_evidence(heard, reference);
        match evidence {
            EarlyEvidence::Pending => {
                let word = tentative_word(heard, reference);
                if self.observe_early_word(source, word, now) {
                    EarlyEvidence::TentativeSpeech
                } else {
                    EarlyEvidence::Pending
                }
            }
            EarlyEvidence::TentativeSpeech if !self.observe_tentative_speech(now) => {
                EarlyEvidence::Pending
            }
            result => result,
        }
    }

    fn observe_early_word(
        &mut self,
        source: EvidenceSource,
        word: Option<&str>,
        now: Instant,
    ) -> bool {
        let accepts = self.accepts_tentative_speech(now);
        match source {
            EvidenceSource::OpeningWindow => {
                if accepts {
                    self.opening_word = word.map(str::to_owned);
                }
                false
            }
            EvidenceSource::RetryWindow => {
                let opening = self.opening_word.take();
                let agrees = accepts && word.is_some() && opening.as_deref() == word;
                if agrees {
                    self.has_tentative_speech = true;
                }
                agrees
            }
            EvidenceSource::PausedSpeech => false,
        }
    }

    pub fn stop_speech(&mut self, sample: u64) {
        self.speech_end = Some(sample);
    }

    pub fn speech_duration_ms(&self, now: Instant) -> u32 {
        self.speech_end.map_or_else(
            || {
                now.saturating_duration_since(self.speech_started)
                    .as_millis()
                    .min(u32::MAX as u128) as u32
            },
            |end| super::milliseconds(end.saturating_sub(self.evidence.speech_start)),
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EarlyEvidence {
    Confirm,
    Echo,
    TentativeSpeech,
    Pending,
}

pub(super) struct Response {
    pub id: Identity,
    pub output: ReplyOutput,
    pub interruptible: bool,
    pub candidate: Option<Candidate>,
    text: Option<mpsc::UnboundedSender<String>>,
    worker: JoinHandle<()>,
    generated: String,
    sequence: u32,
    audio_rate: u32,
    synthesis_rate: u32,
    resampler: Option<LinearResampler>,
    next_audio: Instant,
    pub synthesis_done: bool,
}

pub(super) enum Output {
    SpanStarted(String),
    Audio(Pcm),
    SpanSized(u64),
    Done,
    Failed(String),
}

pub(super) struct ResponseEvent {
    pub id: Identity,
    pub output: Output,
}

impl Response {
    pub fn start(
        reply: OpenedReply,
        audio_rate: u32,
        generation: String,
        interruptible: bool,
        sink: mpsc::Sender<ResponseEvent>,
    ) -> vox_tts::Result<Self> {
        let synthesis_rate = reply.sample_rate;
        let resampler = if synthesis_rate == audio_rate {
            None
        } else {
            Some(
                LinearResampler::create(synthesis_rate as i32, audio_rate as i32).ok_or_else(
                    || vox_tts::Error::Model("could not initialize reply resampler".into()),
                )?,
            )
        };
        let id = Identity {
            response: uuid::Uuid::new_v4().to_string(),
            generation,
        };
        let (text, commands) = mpsc::unbounded_channel();
        let worker = tokio::spawn(pump_response(
            id.clone(),
            reply.input,
            reply.audio,
            commands,
            sink,
        ));
        Ok(Self {
            id,
            output: reply.effective,
            interruptible,
            candidate: None,
            text: Some(text),
            worker,
            generated: String::new(),
            sequence: 0,
            audio_rate,
            synthesis_rate,
            resampler,
            next_audio: Instant::now(),
            synthesis_done: false,
        })
    }

    /// Queues reply text for synthesis.
    ///
    /// An empty delta is rejected, as in Python Vox. Deltas are queued without
    /// waiting, so a burst of text is never dropped; the 64 KiB response text
    /// limit bounds the queue.
    pub fn delta(&mut self, text: String) -> Result<(), &'static str> {
        if self.is_committed() || text.len() > 4096 {
            return Err("expected a response delta of at most 4 KiB before commit");
        }
        if text.is_empty() {
            return Err("response.delta requires 'delta' text");
        }
        if self.generated.len() + text.len() > 65536 {
            return Err("response text limit exceeded");
        }
        self.text
            .as_ref()
            .ok_or("response input is closed")?
            .send(text.clone())
            .map_err(|_| "response input is closed")?;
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
        self.candidate = Some(Candidate::new(request, Instant::now()));
        true
    }

    pub fn continue_held_candidate(&mut self, sample: u64) -> Option<EvidenceRequest> {
        if !self.interruptible {
            return None;
        }
        self.candidate
            .as_mut()?
            .continue_speech(sample, Instant::now())
    }

    pub fn has_evidence(&self, text: &str) -> bool {
        strong_non_echo(text, echo_reference(self.sequence, &self.generated))
    }

    pub fn observe_interruption_evidence(
        &mut self,
        request: EvidenceRequest,
        source: EvidenceSource,
        text: &str,
    ) -> EarlyEvidence {
        let echo_reference = echo_reference(self.sequence, &self.generated);
        let Some(candidate) = self
            .candidate
            .as_mut()
            .filter(|candidate| candidate.evidence == request)
        else {
            return EarlyEvidence::Pending;
        };
        let heard = words(text);
        let reference = words(echo_reference);
        candidate.observe_evidence(source, &heard, &reference, Instant::now())
    }

    pub fn take_echo_reference(&mut self) -> Option<String> {
        (!echo_reference(self.sequence, &self.generated).is_empty())
            .then(|| std::mem::take(&mut self.generated))
    }

    pub fn release_hold(&mut self) -> Option<u64> {
        let candidate = self.candidate.as_mut()?;
        if !std::mem::replace(&mut candidate.held, false) {
            return None;
        }
        self.next_audio = self.next_audio.max(Instant::now());
        Some(candidate.evidence.candidate_id)
    }

    pub fn next_audio_at(&self) -> Instant {
        self.next_audio
    }

    pub fn last_sequence(&self) -> u32 {
        self.sequence
    }

    pub fn audio_sent(&mut self, samples: usize, sent_at: Instant) {
        let duration = Duration::from_secs_f64(samples as f64 / f64::from(self.audio_rate));
        let lateness = sent_at.saturating_duration_since(self.next_audio);
        if self.sequence == 1 || lateness > PLAYOUT_TIMER_GRACE.min(duration / 2) {
            self.next_audio = sent_at;
        }
        self.next_audio += duration;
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

    pub fn playout_boundary(&self, source_sample: u64) -> u64 {
        (source_sample * u64::from(self.audio_rate)).div_ceil(u64::from(self.synthesis_rate))
    }

    fn encode_samples(
        &mut self,
        samples: Vec<f32>,
    ) -> Result<Option<ConversationAudioDelta>, &'static str> {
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

fn echo_reference(sequence: u32, generated: &str) -> &str {
    if sequence == 0 {
        ""
    } else {
        generated
    }
}

pub(super) fn strong_non_echo(text: &str, generated: &str) -> bool {
    let heard = words(text);
    let reference = words(generated);
    is_strong_non_echo(&heard, &reference)
}

fn is_strong_non_echo(words: &[String], assistant: &[String]) -> bool {
    if matches!(words, [first, second] if matches!(
        (first.as_str(), second.as_str()),
        ("uh", "huh") | ("mm", "hmm") | ("uh", "uh") | ("oh", "okay") | ("okay", "okay")
    )) {
        return false;
    }
    if words.len() == 1 {
        return matches!(
            words[0].as_str(),
            "stop" | "wait" | "no" | "cancel" | "hold"
        ) && !assistant.contains(&words[0]);
    }
    if words.len() < 2 {
        return false;
    }
    !is_verbatim_echo(words, assistant)
        && words.iter().filter(|word| assistant.contains(word)).count() * 4 < words.len() * 3
}

fn tentative_word<'a>(heard: &'a [String], reference: &[String]) -> Option<&'a str> {
    let [word] = heard else {
        return None;
    };
    let word_text = word.as_str();
    if word_text.len() < 4
        || !word_text.bytes().all(|byte| byte.is_ascii_alphabetic())
        || matches!(
            word_text,
            "yeah" | "okay" | "sure" | "right" | "correct" | "hello" | "hmmm" | "uhhh" | "ummm"
        )
        || reference.contains(word)
    {
        return None;
    }
    Some(word_text)
}

fn classify_early_evidence(heard: &[String], reference: &[String]) -> EarlyEvidence {
    if heard.len() >= 3 && is_verbatim_echo(heard, reference) {
        EarlyEvidence::Echo
    } else if let [first, second] = heard {
        if first != second
            && !reference.contains(first)
            && !reference.contains(second)
            && is_strong_non_echo(heard, reference)
            && !matches!(
                (first.as_str(), second.as_str()),
                ("all", "right") | ("yeah", "sure") | ("yes", "sure") | ("oh", "right")
            )
        {
            EarlyEvidence::TentativeSpeech
        } else {
            EarlyEvidence::Pending
        }
    } else if is_strong_non_echo(heard, reference) {
        EarlyEvidence::Confirm
    } else {
        EarlyEvidence::Pending
    }
}

fn is_verbatim_echo(words: &[String], reference: &[String]) -> bool {
    reference.windows(words.len()).any(|part| part == words)
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

async fn pump_response(
    id: Identity,
    text: TextInput,
    mut synthesis: Synthesis,
    mut commands: mpsc::UnboundedReceiver<String>,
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
                Event::SpanStarted { text } => {
                    sink.send(ResponseEvent {
                        id: id.clone(),
                        output: Output::SpanStarted(text),
                    })
                    .await
                    .map_err(|_| vox_tts::Error::Cancelled)?;
                }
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
                Event::SpanSized { through_sample } => {
                    sink.send(ResponseEvent {
                        id: id.clone(),
                        output: Output::SpanSized(through_sample),
                    })
                    .await
                    .map_err(|_| vox_tts::Error::Cancelled)?;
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
    use super::*;

    fn classify_early_evidence(text: &str, generated: &str) -> EarlyEvidence {
        super::classify_early_evidence(&words(text), &words(generated))
    }

    fn response_with_text(text: &str) -> Response {
        Response {
            id: Identity {
                response: "r1".into(),
                generation: "g1".into(),
            },
            output: ReplyOutput {
                model: "kokoro-tts:v1.0",
                voice: "af_heart".into(),
                language: "en".into(),
                speed: 1.0,
                generation: Default::default(),
            },
            interruptible: true,
            candidate: None,
            text: None,
            worker: tokio::spawn(async {}),
            generated: text.into(),
            sequence: 0,
            audio_rate: 24_000,
            synthesis_rate: 24_000,
            resampler: None,
            next_audio: Instant::now(),
            synthesis_done: false,
        }
    }

    fn send_pacing_frame(response: &mut Response, sent_at: Instant) {
        let frame = response
            .encode_audio(Pcm {
                samples: vec![0.1; 480],
                sample_rate: 24_000,
            })
            .unwrap()
            .unwrap();
        response.audio_sent(frame.audio.len() / 2, sent_at);
    }

    #[tokio::test]
    async fn a_burst_of_deltas_is_queued_in_order_and_empty_deltas_are_rejected() {
        let mut response = response_with_text("");
        let (text, mut queued) = mpsc::unbounded_channel();
        response.text = Some(text);
        for index in 0..200 {
            response.delta(format!("word{index} ")).unwrap();
            assert!(response.delta(String::new()).is_err());
        }
        for index in 0..200 {
            assert_eq!(queued.recv().await.unwrap(), format!("word{index} "));
        }
        assert!(queued.try_recv().is_err());
        assert!(response.delta("x".repeat(4097)).is_err());
        assert!(response.commit());
        assert!(response.delta("late".into()).is_err());
    }

    #[tokio::test]
    async fn rtc_span_boundary_counts_resampled_audio_including_the_final_tail() {
        let mut response = response_with_text("First. Second.");
        response.audio_rate = 48_000;
        response.resampler = LinearResampler::create(24_000, 48_000);
        assert!(response.resampler.is_some());
        let mut sent = 0;
        for size in [480, 211, 480, 473] {
            if let Some(packet) = response
                .encode_audio(Pcm {
                    samples: vec![0.1; size],
                    sample_rate: 24_000,
                })
                .unwrap()
            {
                sent += packet.audio.len() / 2;
            }
        }
        if let Some(tail) = response.flush_audio().unwrap() {
            sent += tail.audio.len() / 2;
        }
        assert_eq!(
            sent as u64,
            response.playout_boundary(480 + 211 + 480 + 473)
        );
        assert_eq!(response.playout_boundary(480 + 211), 1_382);
    }

    #[tokio::test]
    async fn scheduling_jitter_does_not_accumulate_over_a_continuous_reply() {
        let mut response = response_with_text("A long reply.");
        let frame = Duration::from_millis(20);
        let start = response.next_audio_at() + Duration::from_millis(200);
        for index in 0..50 {
            let scheduled = start + frame * index;
            let sent = if index == 0 {
                scheduled
            } else {
                scheduled + Duration::from_millis(2)
            };
            send_pacing_frame(&mut response, sent);
            assert_eq!(response.next_audio_at(), scheduled + frame);
        }
    }

    #[tokio::test]
    async fn late_synthesis_does_not_send_a_burst_to_recover_missed_time() {
        let mut response = response_with_text("The next phrase took longer.");
        let frame = Duration::from_millis(20);
        let start = response.next_audio_at();
        send_pacing_frame(&mut response, start);
        let delayed = start + Duration::from_millis(200);
        send_pacing_frame(&mut response, delayed);
        assert_eq!(response.next_audio_at(), delayed + frame);
        send_pacing_frame(&mut response, delayed + frame + Duration::from_millis(1));
        assert_eq!(response.next_audio_at(), delayed + frame * 2);
    }

    #[tokio::test]
    async fn releasing_a_hold_discards_a_stale_deadline_but_preserves_pending_playout() {
        let mut response = response_with_text("Continue the interrupted reply.");
        let stale = Instant::now() - Duration::from_secs(1);
        response.next_audio = stale;
        assert!(response.begin_candidate(EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        }));
        let resumed = Instant::now();
        assert_eq!(response.release_hold(), Some(7));
        assert!(response.next_audio_at() >= resumed);

        let upcoming = Instant::now() + Duration::from_secs(1);
        response.next_audio = upcoming;
        response.candidate = None;
        assert!(response.begin_candidate(EvidenceRequest {
            speech_start: 1024,
            candidate_id: 8,
        }));
        assert_eq!(response.release_hold(), Some(8));
        assert_eq!(response.next_audio_at(), upcoming);
    }

    #[tokio::test]
    async fn a_reply_with_no_emitted_audio_cannot_mask_an_interruption_as_echo() {
        let mut response = response_with_text("This is the next stop.");
        let request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        assert!(response.begin_candidate(request));
        assert_eq!(
            response.observe_interruption_evidence(request, EvidenceSource::OpeningWindow, "Stop."),
            EarlyEvidence::Confirm
        );
        assert!(response.has_evidence("Stop."));
        response
            .encode_audio(Pcm {
                samples: vec![0.1; 480],
                sample_rate: 24_000,
            })
            .unwrap()
            .unwrap();
        assert_eq!(
            response.observe_interruption_evidence(request, EvidenceSource::OpeningWindow, "Stop."),
            EarlyEvidence::Pending
        );
        assert!(!response.has_evidence("Stop."));
    }

    #[tokio::test]
    async fn an_early_echo_resume_preserves_the_candidate_for_later_user_speech() {
        let mut response = response_with_text("The ferry is approaching the shore");
        response
            .encode_audio(Pcm {
                samples: vec![0.1; 480],
                sample_rate: 24_000,
            })
            .unwrap()
            .unwrap();
        let request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        assert!(response.begin_candidate(request));
        assert_eq!(
            response.observe_interruption_evidence(
                EvidenceRequest {
                    candidate_id: 6,
                    ..request
                },
                EvidenceSource::OpeningWindow,
                "Approaching the shore."
            ),
            EarlyEvidence::Pending
        );
        assert_eq!(
            response.observe_interruption_evidence(
                request,
                EvidenceSource::OpeningWindow,
                "Approaching the shore."
            ),
            EarlyEvidence::Echo
        );
        assert_eq!(response.release_hold(), Some(7));
        assert_eq!(response.release_hold(), None);
        assert!(!response.begin_candidate(request));
        assert!(response.has_evidence("Approaching the shore, could you go back please?"));
    }

    #[tokio::test]
    async fn a_continuing_speaker_keeps_the_same_hold_without_extending_it() {
        let mut response = response_with_text("I am still speaking.");
        let initial_request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        assert!(response.begin_candidate(initial_request));
        let candidate = response.candidate.as_mut().unwrap();
        let deadline = candidate.deadline();
        candidate.stop_speech(2_112);
        assert_eq!(candidate.speech_duration_ms(Instant::now()), 100);

        let resumed = response.continue_held_candidate(8_192).unwrap();
        assert_eq!(resumed.candidate_id, initial_request.candidate_id);
        assert_eq!(resumed.speech_start, 8_192);
        let candidate = response.candidate.as_mut().unwrap();
        assert_eq!(candidate.deadline(), deadline);
        candidate.stop_speech(9_792);
        assert_eq!(candidate.speech_duration_ms(Instant::now()), 100);
        assert_eq!(
            response.observe_interruption_evidence(
                initial_request,
                EvidenceSource::OpeningWindow,
                "Please change direction."
            ),
            EarlyEvidence::Pending
        );
        assert_eq!(
            response.observe_interruption_evidence(
                resumed,
                EvidenceSource::OpeningWindow,
                "Please change direction."
            ),
            EarlyEvidence::Confirm
        );

        assert_eq!(response.release_hold(), Some(initial_request.candidate_id));
        assert_eq!(response.continue_held_candidate(16_384), None);
        assert_eq!(response.release_hold(), None);
    }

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
        assert_eq!(
            classify_early_evidence("Stop.", reply),
            EarlyEvidence::Confirm
        );
        assert_eq!(
            classify_early_evidence("uh huh", reply),
            EarlyEvidence::Pending
        );
        assert_eq!(
            classify_early_evidence("getting there", reply),
            EarlyEvidence::TentativeSpeech
        );
        assert!(strong_non_echo("getting there", reply));
        assert!(!strong_non_echo("mm-hmm", reply));
        assert_eq!(
            classify_early_evidence("stop", "This is the next stop"),
            EarlyEvidence::Pending
        );
    }

    #[test]
    fn tentative_speech_extends_only_a_live_hold_and_never_renews_its_cap() {
        let start = Instant::now();
        let request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        let mut candidate = Candidate::new(request, start);
        assert_eq!(candidate.deadline(), Some(start + EVIDENCE_DEADLINE));
        candidate.observe_tentative_speech(start + Duration::from_millis(800));
        assert_eq!(candidate.deadline(), Some(start + SPEECH_EVIDENCE_DEADLINE));
        candidate.continue_speech(8_192, start + Duration::from_millis(1100));
        candidate.observe_tentative_speech(start + Duration::from_millis(1200));
        assert_eq!(candidate.deadline(), Some(start + SPEECH_EVIDENCE_DEADLINE));

        let mut stopped = Candidate::new(request, start);
        stopped.stop_speech(1024);
        stopped.observe_tentative_speech(start + Duration::from_millis(800));
        assert_eq!(stopped.deadline(), Some(start + EVIDENCE_DEADLINE));

        let mut expired = Candidate::new(request, start);
        expired.observe_tentative_speech(start + EVIDENCE_DEADLINE);
        assert_eq!(expired.deadline(), Some(start + EVIDENCE_DEADLINE));
    }

    #[tokio::test]
    async fn two_current_decodes_can_extend_the_hold_without_cancelling_on_one_word() {
        let mut response = response_with_text("The ferry is approaching the shore");
        let request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        assert!(response.begin_candidate(request));
        let original = response.candidate.as_ref().unwrap().deadline().unwrap();
        assert_eq!(
            response.observe_interruption_evidence(
                request,
                EvidenceSource::OpeningWindow,
                "Saturday"
            ),
            EarlyEvidence::Pending
        );
        assert_eq!(
            response.candidate.as_ref().unwrap().deadline(),
            Some(original - EVIDENCE_DEADLINE + OPENING_RETRY_DEADLINE)
        );
        assert_eq!(
            response.observe_interruption_evidence(
                request,
                EvidenceSource::RetryWindow,
                "Saturday."
            ),
            EarlyEvidence::TentativeSpeech
        );
        assert_eq!(
            response.candidate.as_ref().unwrap().deadline(),
            Some(original - EVIDENCE_DEADLINE + SPEECH_EVIDENCE_DEADLINE)
        );
        assert!(!response.has_evidence("Saturday."));
    }

    #[test]
    fn an_eligible_opening_keeps_the_hold_for_a_bounded_retry() {
        let start = Instant::now();
        let request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        let reference = words("The ferry is approaching the shore");
        let mut candidate = Candidate::new(request, start);
        assert_eq!(
            candidate.observe_evidence(
                EvidenceSource::OpeningWindow,
                &words("Saturday."),
                &reference,
                start + Duration::from_millis(668),
            ),
            EarlyEvidence::Pending
        );
        assert_eq!(candidate.deadline(), Some(start + OPENING_RETRY_DEADLINE));

        let retry_at = start + Duration::from_millis(1026);
        assert_eq!(
            candidate.observe_evidence(
                EvidenceSource::RetryWindow,
                &words("Saturday, August."),
                &reference,
                retry_at,
            ),
            EarlyEvidence::TentativeSpeech
        );
        assert_eq!(candidate.deadline(), Some(start + SPEECH_EVIDENCE_DEADLINE));
    }

    #[test]
    fn a_retry_that_does_not_corroborate_drops_the_allowance() {
        let start = Instant::now();
        let request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        let mut candidate = Candidate::new(request, start);
        candidate.observe_early_word(
            EvidenceSource::OpeningWindow,
            Some("saturday"),
            start + Duration::from_millis(650),
        );
        assert_eq!(candidate.deadline(), Some(start + OPENING_RETRY_DEADLINE));
        assert!(!candidate.observe_early_word(
            EvidenceSource::RetryWindow,
            Some("sunday"),
            start + Duration::from_millis(1050),
        ));
        assert_eq!(candidate.deadline(), Some(start + EVIDENCE_DEADLINE));
    }

    #[test]
    fn early_word_agreement_cannot_reopen_an_expired_or_stopped_hold() {
        let start = Instant::now();
        let request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        let mut candidate = Candidate::new(request, start);
        let opening = start + Duration::from_millis(500);
        let retry = start + Duration::from_millis(850);
        assert!(!candidate.observe_early_word(
            EvidenceSource::OpeningWindow,
            Some("saturday"),
            opening
        ));
        assert!(!candidate.observe_early_word(
            EvidenceSource::RetryWindow,
            Some("saturday"),
            start + OPENING_RETRY_DEADLINE
        ));
        assert_eq!(candidate.deadline(), Some(start + EVIDENCE_DEADLINE));

        let mut stopped = Candidate::new(request, start);
        assert!(!stopped.observe_early_word(
            EvidenceSource::OpeningWindow,
            Some("saturday"),
            opening
        ));
        stopped.stop_speech(1024);
        assert!(!stopped.observe_early_word(EvidenceSource::RetryWindow, Some("saturday"), retry));
        assert_eq!(stopped.deadline(), Some(start + EVIDENCE_DEADLINE));

        let mut empty_retry = Candidate::new(request, start);
        assert!(!empty_retry.observe_early_word(
            EvidenceSource::OpeningWindow,
            Some("saturday"),
            opening
        ));
        assert!(!empty_retry.observe_early_word(EvidenceSource::RetryWindow, None, retry));
        assert!(!empty_retry.observe_early_word(
            EvidenceSource::RetryWindow,
            Some("saturday"),
            retry
        ));
        assert_eq!(empty_retry.deadline(), Some(start + EVIDENCE_DEADLINE));
    }

    #[tokio::test]
    async fn early_word_agreement_does_not_cross_speech_onsets_or_accept_echo() {
        let mut response = response_with_text("The ferry is approaching the shore");
        response
            .encode_audio(Pcm {
                samples: vec![0.1; 480],
                sample_rate: 24_000,
            })
            .unwrap()
            .unwrap();
        let request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        assert!(response.begin_candidate(request));
        let original = response.candidate.as_ref().unwrap().deadline();
        for word in ["ferry", "okay", "uh", "23"] {
            assert_eq!(
                response.observe_interruption_evidence(
                    request,
                    EvidenceSource::OpeningWindow,
                    word
                ),
                EarlyEvidence::Pending
            );
            assert_eq!(
                response.observe_interruption_evidence(request, EvidenceSource::RetryWindow, word),
                EarlyEvidence::Pending
            );
        }
        assert_eq!(
            response.observe_interruption_evidence(
                request,
                EvidenceSource::OpeningWindow,
                "Saturday"
            ),
            EarlyEvidence::Pending
        );
        assert_eq!(
            response.observe_interruption_evidence(
                request,
                EvidenceSource::PausedSpeech,
                "Saturday"
            ),
            EarlyEvidence::Pending
        );
        assert_eq!(
            response.observe_interruption_evidence(request, EvidenceSource::RetryWindow, "Sunday"),
            EarlyEvidence::Pending
        );
        assert_eq!(
            response.observe_interruption_evidence(
                request,
                EvidenceSource::OpeningWindow,
                "Saturday"
            ),
            EarlyEvidence::Pending
        );
        let resumed = response.continue_held_candidate(1024).unwrap();
        assert_eq!(
            response.observe_interruption_evidence(
                resumed,
                EvidenceSource::RetryWindow,
                "Saturday"
            ),
            EarlyEvidence::Pending
        );
        assert_eq!(response.candidate.as_ref().unwrap().deadline(), original);
    }

    #[tokio::test]
    async fn only_current_non_echo_words_can_keep_a_reply_held() {
        let mut response = response_with_text("The ferry is approaching the shore");
        response
            .encode_audio(Pcm {
                samples: vec![0.1; 480],
                sample_rate: 24_000,
            })
            .unwrap()
            .unwrap();
        let request = EvidenceRequest {
            speech_start: 512,
            candidate_id: 7,
        };
        assert!(response.begin_candidate(request));
        let deadline = response.candidate.as_ref().unwrap().deadline().unwrap();

        for text in [
            "The shore.",
            "Uh huh.",
            "Ferry ferry.",
            "Stop ferry.",
            "All right.",
            "Yeah sure.",
        ] {
            assert_eq!(
                response.observe_interruption_evidence(
                    request,
                    EvidenceSource::OpeningWindow,
                    text
                ),
                EarlyEvidence::Pending
            );
        }
        let stale_request = EvidenceRequest {
            speech_start: 0,
            ..request
        };
        assert_eq!(
            response.observe_interruption_evidence(
                stale_request,
                EvidenceSource::OpeningWindow,
                "Wait please."
            ),
            EarlyEvidence::Pending
        );
        assert_eq!(
            response.candidate.as_ref().unwrap().deadline(),
            Some(deadline)
        );

        assert_eq!(
            response.observe_interruption_evidence(
                request,
                EvidenceSource::OpeningWindow,
                "Wait please."
            ),
            EarlyEvidence::TentativeSpeech
        );
        assert_eq!(
            response.candidate.as_ref().unwrap().deadline(),
            Some(deadline - EVIDENCE_DEADLINE + SPEECH_EVIDENCE_DEADLINE)
        );
        assert_eq!(
            response.observe_interruption_evidence(
                request,
                EvidenceSource::RetryWindow,
                "Approaching the shore."
            ),
            EarlyEvidence::Echo
        );
        assert_eq!(response.release_hold(), Some(request.candidate_id));
        assert_eq!(response.candidate.as_ref().unwrap().deadline(), None);
    }

    #[test]
    fn only_a_verbatim_phrase_is_enough_to_release_an_early_hold_as_echo() {
        let reply = "The ferry is approaching the shore";
        assert_eq!(
            classify_early_evidence("Approaching the shore.", reply),
            EarlyEvidence::Echo
        );
        assert_eq!(
            classify_early_evidence("The shore.", reply),
            EarlyEvidence::Pending
        );
        assert_eq!(
            classify_early_evidence("The shore ferry.", reply),
            EarlyEvidence::Pending
        );
        assert!(strong_non_echo("Can you go back?", reply));
    }
}
