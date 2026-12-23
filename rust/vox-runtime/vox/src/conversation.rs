mod response;
mod settings;

pub(crate) use settings::is_turn_detector;
pub(crate) mod spoken_history;

use std::{
    collections::HashSet,
    future::{pending, Future},
    pin::Pin,
    sync::Arc,
    time::Duration,
};

use sync_wrapper::SyncWrapper;
use tokio::{
    sync::mpsc,
    task::JoinHandle,
    time::{sleep_until, timeout, Instant},
};
use tonic::Status;
use vox_stt::{
    EvidenceControl, EvidenceRequest, LiveEvent, LiveFormat, LiveInput, LiveOutput, LiveSession,
    SmartTurn, TranscriptSegment, SAMPLE_RATE,
};

use crate::{
    models::Kind,
    speech::{timestamps::Word, LiveMetadata, LIVE_METADATA_BUDGET},
    speech_context, Vox,
};

use self::{
    response::{EarlyEvidence, Identity, Output, Response, ResponseEvent},
    settings::Settings,
    spoken_history::{PendingResolution, Resolution, Snapshot},
};
use crate::grpc::{
    model_selection_status,
    wire::{self, converse_client_message::Msg as Command, converse_server_message::Msg as Event},
};
use crate::synthesis::SessionVoice;

type Sink = mpsc::Sender<Event>;

#[async_trait::async_trait]
pub(crate) trait OutputPlayout: Send + Sync {
    fn begin(&self, response: &str);
    async fn drained(&self, response: &str, through_sequence: u32);
    fn start_span(&self, response: &str, text: String);
    fn size_span(&self, response: &str, through_sample: u64);
    fn clear_and_snapshot(&self, response: &str) -> Option<Snapshot>;
}
const MAX_TRANSCRIPT_BYTES: usize = 64 * 1024;
const MAX_TIMED_WORDS: usize = 4096;
const MAX_GENERATIONS: usize = 4096;
const OUTPUT_DEADLINE: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Idle,
    Listening,
    Thinking,
    Speaking,
    Interrupted,
}

impl State {
    fn name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Listening => "listening",
            Self::Thinking => "thinking",
            Self::Speaking => "speaking",
            Self::Interrupted => "interrupted",
        }
    }
}

/// Runs one conversation from its first `session.update` until its client
/// closes the command stream.
///
/// A `session.update` naming an unknown model, voice, profile or detector is
/// answered with a recoverable `command_invalid` error, and the conversation
/// waits for another `session.update` before it opens recognition. Capacity
/// and engine failures end the conversation with an error status.
pub(crate) async fn run(
    vox: Arc<Vox>,
    model: SmartTurn,
    mut update: wire::ConversationSessionUpdate,
    mut commands: mpsc::Receiver<Option<Command>>,
    output: Sink,
    playout: Option<Arc<dyn OutputPlayout>>,
) -> Result<(), Status> {
    let (voice, settings) = loop {
        match configure(&vox, update).await {
            Ok(configured) => break configured,
            Err(status) if rejects_configuration(&status) => {
                publish(
                    &output,
                    command_error("command_invalid", status.message(), ""),
                )
                .await?;
                match next_session_update(&mut commands, &output).await? {
                    Some(next) => update = next,
                    None => return Ok(()),
                }
            }
            Err(status) => return Err(status),
        }
    };
    let LiveSession { input, output: stt } = vox
        .stt
        .open_conversation(
            LiveFormat {
                sample_rate: settings.sample_rate,
                channels: 1,
            },
            model,
            settings.recognition,
        )
        .map_err(|error| match error {
            vox_stt::Error::Busy => Status::resource_exhausted(error.to_string()),
            _ => Status::unavailable(error.to_string()),
        })?;
    let evidence = input.evidence_control();
    let mut audio = AudioFeed::new(input);
    let (tts_events, tts) = mpsc::channel(1);
    publish(
        &output,
        Event::SessionCreated(wire::ConversationSessionCreated {
            turn_profile: settings.turn_profile.clone(),
            policy: Some(settings.policy()),
            turn_previews: settings.recognition.turn_previews,
            turn_detector: settings::TURN_DETECTOR.into(),
            stt_model: crate::speech::PARAKEET_MODEL.into(),
            tts_model: vox
                .tts
                .session_model(&voice)
                .map_err(|error| Status::unavailable(error.to_string()))?,
            voice: voice.name().into(),
            language: settings.language.clone(),
            sample_rate: settings.sample_rate,
            vad_backend: settings::VAD.into(),
        }),
    )
    .await?;
    let mut session = Session {
        vox,
        settings,
        voice,
        playout,
        output,
        evidence,
        tts_events,
        state: State::Idle,
        response: None,
        spoken: None,
        pending_transcript: None,
        generations: HashSet::new(),
        next_candidate: 0,
        turn: TurnText::default(),
        trace_interruption: std::env::var_os("VOX_LIVE_GRPC_TRACE_EVIDENCE")
            .is_some_and(|value| value == "1"),
    };
    session.drive(commands, &mut audio, stt, tts).await
}

struct Session {
    vox: Arc<Vox>,
    settings: Settings,
    voice: SessionVoice,
    playout: Option<Arc<dyn OutputPlayout>>,
    output: Sink,
    evidence: EvidenceControl,
    tts_events: mpsc::Sender<ResponseEvent>,
    state: State,
    response: Option<Response>,
    spoken: Option<PendingResolution>,
    pending_transcript: Option<PendingTranscript>,
    generations: HashSet<String>,
    next_candidate: u64,
    turn: TurnText,
    trace_interruption: bool,
}

impl Session {
    async fn drive(
        &mut self,
        mut commands: mpsc::Receiver<Option<Command>>,
        audio: &mut AudioFeed,
        mut stt: LiveOutput,
        mut tts: mpsc::Receiver<ResponseEvent>,
    ) -> Result<(), Status> {
        let mut eof = false;
        let mut stt_done = false;
        let mut pending_pcm = None;
        loop {
            if eof && stt_done && self.response.is_none() && self.pending_transcript.is_none() {
                self.flush_spoken_history().await?;
                return Ok(());
            }
            let deadline = self
                .response
                .as_ref()
                .and_then(|response| response.candidate.as_ref())
                .and_then(response::Candidate::deadline);
            let next_audio = self.response.as_ref().map(Response::next_audio_at);
            let draining = self
                .response
                .as_ref()
                .filter(|response| response.synthesis_done);
            let drain_done = draining.is_some();
            let playout = self.playout.clone();
            let drain_response =
                draining.map(|response| (response.id.response.clone(), response.last_sequence()));
            let has_pcm = pending_pcm.is_some();
            tokio::select! {
                biased;
                speech = stt.next_event(), if !stt_done => match speech {
                    Ok(Some(event)) => self.speech(event).await?,
                    Ok(None) => stt_done = true,
                    Err(error) => {
                        self.terminate("session_failed", "").await?;
                        self.flush_spoken_history().await?;
                        self.emit(command_error("session_failed", &error.to_string(), "")).await?;
                        return Ok(());
                    }
                },
                _ = wait_deadline(deadline) => self.resume_candidate_audio().await?,
                Some(spoken) = PendingResolution::ready(self.spoken.as_mut()) => {
                    self.spoken.take();
                    self.emit(Event::ResponseSpokenText(spoken)).await?;
                }
                metadata = PendingTranscript::ready(self.pending_transcript.as_mut()) => {
                    if let Some(transcript) = self.pending_transcript.take() {
                        self.publish_final_transcript(transcript.finish(metadata)).await?;
                    }
                }
                _ = wait_for_response_playout(next_audio, playout.as_deref(), drain_response.as_ref()), if deadline.is_none() && drain_done => self.finish_response().await?,
                event = receive_audio(next_audio, &mut tts), if deadline.is_none() && !drain_done => if let Some(event) = event { self.audio(event).await?; },
                result = audio.flush_pending(&mut pending_pcm), if has_pcm => result?,
                command = commands.recv(), if !eof && !has_pcm => match command {
                    Some(Some(Command::AudioAppend(packet))) => {
                        match AudioFeed::decode_packet(packet, self.settings.sample_rate) {
                            Ok(pcm) => pending_pcm = Some(pcm),
                            Err(error) => self.error("command_invalid", error, "").await?,
                        }
                    }
                    Some(command) => self.command(command).await?,
                    None => { eof = true; audio.finish(); self.commit_active().await?; }
                },
            }
        }
    }

    async fn command(&mut self, command: Option<Command>) -> Result<(), Status> {
        match command {
            Some(Command::AudioAppend(_)) => Err(Status::internal("PCM input was not routed")),
            Some(Command::ResponseStart(command)) => self.start(command).await,
            Some(Command::ResponseDelta(command)) => self.delta(command).await,
            Some(Command::ResponseCommit(command)) => self.commit(&command.generation_id).await,
            Some(Command::ResponseCancel(command)) => self.cancel(&command.generation_id).await,
            Some(Command::ResponseReplaceText(command)) => self.replace(command).await,
            Some(Command::SessionUpdate(_)) => {
                self.error("command_invalid", "session already configured", "")
                    .await
            }
            None => {
                self.error("command_invalid", "unknown message kind", "")
                    .await
            }
        }
    }

    async fn start(&mut self, command: wire::ConversationResponseStart) -> Result<(), Status> {
        let generation = &command.generation_id;
        if generation.len() > 128
            || (!generation.is_empty() && self.generations.len() >= MAX_GENERATIONS)
        {
            return self
                .error(
                    "command_invalid",
                    "generation identity limit exceeded",
                    generation,
                )
                .await;
        }
        if self.reject_response_before_final(generation).await? {
            return Ok(());
        }
        let supersedes = &command.supersedes_generation_id;
        if !supersedes.is_empty() {
            if generation.is_empty() || generation == supersedes {
                return self
                    .error(
                        "command_invalid",
                        "replacement requires distinct generation IDs",
                        generation,
                    )
                    .await;
            }
            if !self
                .response
                .as_ref()
                .is_some_and(|active| active.id.generation == *supersedes)
            {
                return self
                    .error(
                        "response_stale_generation",
                        "stale response generation",
                        generation,
                    )
                    .await;
            }
        } else if let Some(active) = &self.response {
            if !active.is_committed() && active.id.generation == *generation {
                return Ok(());
            }
            return self
                .error(
                    "response_already_active",
                    "response already active",
                    generation,
                )
                .await;
        }
        if !generation.is_empty() && self.generations.contains(generation) {
            return self
                .error(
                    "response_stale_generation",
                    "response generation has already been used",
                    generation,
                )
                .await;
        }
        let mut output = command.output.unwrap_or_default();
        if let Some(model) = &mut output.model {
            match self.vox.select_requested_model(model, Kind::Tts) {
                Ok(selected) if selected != model.as_str() => *model = selected.into(),
                Ok(_) => (),
                Err(error) => {
                    return self
                        .error("command_invalid", error.message(), generation)
                        .await
                }
            }
        }
        let reply = self.vox.tts.open_reply(&self.voice, output).await;
        let response = match reply.and_then(|reply| {
            Response::start(
                reply,
                self.settings.sample_rate,
                generation.clone(),
                self.settings.allow_interruptions && command.allow_interruptions.unwrap_or(true),
                self.tts_events.clone(),
            )
        }) {
            Ok(response) => response,
            Err(error) => {
                let code = match &error {
                    vox_tts::Error::Busy => "response_busy",
                    vox_tts::Error::Closed
                    | vox_tts::Error::Cancelled
                    | vox_tts::Error::WorkerInterrupted(_)
                    | vox_tts::Error::WorkerUnavailable(_)
                    | vox_tts::Error::Model(_) => "response_failed",
                    _ => "command_invalid",
                };
                return self.error(code, &error.to_string(), generation).await;
            }
        };
        if !supersedes.is_empty() {
            self.terminate("superseded", generation).await?;
        }
        if let Some(playout) = &self.playout {
            playout.begin(&response.id.response);
        }
        self.emit(Event::ResponseCreated(wire::ConversationResponseCreated {
            response_id: response.id.response.clone(),
            generation_id: response.id.generation.clone(),
            output: Some(response.output.clone().into()),
            supersedes_generation_id: command.supersedes_generation_id,
        }))
        .await?;
        self.response = Some(response);
        if !generation.is_empty() {
            self.generations.insert(generation.clone());
        }
        self.transition(State::Thinking).await
    }

    async fn delta(&mut self, command: wire::ConversationResponseDelta) -> Result<(), Status> {
        if !self.matches_generation(&command.generation_id) {
            return self.no_match(&command.generation_id).await;
        }
        let Some(response) = self.response.as_mut() else {
            return Ok(());
        };
        if let Err(error) = response.delta(command.delta) {
            return self
                .error("command_invalid", error, &command.generation_id)
                .await;
        }
        if let Some(allowed) = command.allow_interruptions {
            response.interruptible = self.settings.allow_interruptions && allowed;
            if !response.interruptible {
                self.reject_candidate("response_uninterruptible").await?;
            }
        }
        Ok(())
    }

    async fn commit(&mut self, generation: &str) -> Result<(), Status> {
        if self.response.is_none() && generation.is_empty() {
            return Ok(());
        }
        if !self.matches_generation(generation) {
            return self.no_match(generation).await;
        }
        self.commit_active().await
    }

    async fn commit_active(&mut self) -> Result<(), Status> {
        let Some(response) = self.response.as_mut() else {
            return Ok(());
        };
        let id = response.id.clone();
        if response.commit() {
            self.emit(Event::ResponseCommitted(
                wire::ConversationResponseCommitted {
                    response_id: id.response,
                    generation_id: id.generation,
                },
            ))
            .await?;
        }
        Ok(())
    }

    async fn cancel(&mut self, generation: &str) -> Result<(), Status> {
        if self.response.is_none() && generation.is_empty() {
            return Ok(());
        }
        if !self.matches_generation(generation) {
            return self.no_match(generation).await;
        }
        self.terminate("client_cancelled", "").await?;
        self.transition(self.turn.idle_state()).await
    }

    async fn replace(
        &mut self,
        command: wire::ConversationResponseReplaceText,
    ) -> Result<(), Status> {
        if command.text.trim().is_empty() || command.text.len() > 4096 {
            return self
                .error(
                    "command_invalid",
                    "expected replacement text of at most 4 KiB",
                    "",
                )
                .await;
        }
        if self.reject_response_before_final("").await? {
            return Ok(());
        }
        let supersedes_generation_id = self
            .response
            .as_ref()
            .map(|response| response.id.generation.clone())
            .unwrap_or_default();
        let generation_id = if supersedes_generation_id.is_empty() {
            if self.response.is_some() {
                self.terminate("client_cancelled", "").await?;
            }
            String::new()
        } else {
            format!("replace_{}", uuid::Uuid::new_v4())
        };
        self.start(wire::ConversationResponseStart {
            allow_interruptions: command.allow_interruptions,
            generation_id: generation_id.clone(),
            supersedes_generation_id,
            ..Default::default()
        })
        .await?;
        if !self.matches_generation(&generation_id) {
            return Ok(());
        }
        self.delta(wire::ConversationResponseDelta {
            delta: command.text,
            generation_id: generation_id.clone(),
            ..Default::default()
        })
        .await?;
        self.commit(&generation_id).await
    }

    async fn reject_response_before_final(&self, generation: &str) -> Result<bool, Status> {
        if !self.turn.is_in_progress() && self.pending_transcript.is_none() {
            return Ok(false);
        }
        self.error(
            "response_rejected_user_speech",
            "user turn is still open",
            generation,
        )
        .await?;
        Ok(true)
    }

    async fn speech(&mut self, event: LiveEvent) -> Result<(), Status> {
        match event {
            LiveEvent::SpeechStarted { sample } => self.speech_started(sample).await,
            LiveEvent::SpeechStopped { sample } => {
                if let Some(candidate) = self
                    .response
                    .as_mut()
                    .and_then(|response| response.candidate.as_mut())
                {
                    candidate.stop_speech(sample);
                }
                self.emit(Event::SpeechStopped(wire::ConversationSpeechStopped {
                    timestamp_ms: milliseconds(sample),
                }))
                .await
            }
            LiveEvent::InterruptionEvidence {
                request,
                source,
                text,
            } => {
                if !self.evidence.accepts(request) {
                    return Ok(());
                }
                let evidence = self
                    .response
                    .as_mut()
                    .map_or(EarlyEvidence::Pending, |response| {
                        response.observe_interruption_evidence(request, source, &text)
                    });
                if let Some(response) = self.response.as_ref().filter(|_| self.trace_interruption) {
                    if let Some(candidate) = &response.candidate {
                        let now = Instant::now();
                        let age_ms = candidate.hold_age(now).as_millis();
                        let remaining_ms = candidate
                            .deadline()
                            .map(|deadline| deadline.saturating_duration_since(now).as_millis());
                        tracing::info!("VOX_INTERRUPTION_EVIDENCE response={} candidate={} source={source:?} decision={evidence:?} age_ms={age_ms} remaining_ms={remaining_ms:?}", response.id.response, request.candidate_id);
                    }
                }
                match evidence {
                    EarlyEvidence::Confirm => self.confirm_interruption(&text).await,
                    EarlyEvidence::Echo => {
                        self.evidence.request(None);
                        self.resume_candidate_audio().await
                    }
                    EarlyEvidence::Pending | EarlyEvidence::TentativeSpeech => Ok(()),
                }
            }
            LiveEvent::EndpointScored {
                probability,
                end_sample,
                complete,
            } => {
                if complete {
                    self.turn.probability = Some(probability);
                }
                self.emit(Event::TurnEouPredicted(
                    wire::ConversationTurnEouPredicted {
                        probability,
                        threshold: vox_stt::ENDPOINT_COMPLETION_THRESHOLD,
                        decision: if complete { "complete" } else { "incomplete" }.into(),
                        action: if complete { "commit" } else { "wait" }.into(),
                        delay_ms: 0,
                        turn_detector: settings::TURN_DETECTOR.into(),
                        start_ms: milliseconds(self.turn.speech_start.unwrap_or(end_sample)),
                        end_ms: milliseconds(end_sample),
                    },
                ))
                .await
            }
            LiveEvent::TurnPreview { id, segment } => self.offer_preview(id, segment).await,
            LiveEvent::Transcript(segment) => self.turn.append(segment),
            LiveEvent::StreamPartial { .. } => Ok(()),
            LiveEvent::ContextAudio(audio) => {
                self.turn.context_audio = Some(audio);
                Ok(())
            }
            LiveEvent::UtteranceCompleted { end_sample } => self.finish_turn(end_sample).await,
            LiveEvent::UtteranceDiscarded => self.discard_unrecognized_turn().await,
        }
    }

    async fn discard_unrecognized_turn(&mut self) -> Result<(), Status> {
        self.revoke_preview().await?;
        self.turn = TurnText::default();
        self.evidence.request(None);
        self.reject_candidate("transcription_unavailable").await?;
        if self.response.is_none() {
            self.transition(State::Idle).await?;
        }
        self.error(
            "transcription_unavailable",
            "Transcription of this turn failed. Please repeat your turn.",
            "",
        )
        .await
    }

    async fn speech_started(&mut self, sample: u64) -> Result<(), Status> {
        self.revoke_preview().await?;
        self.turn.speech_start.get_or_insert(sample);
        self.emit(Event::SpeechStarted(wire::ConversationSpeechStarted {
            timestamp_ms: milliseconds(sample),
        }))
        .await?;
        if let Some(request) = self
            .response
            .as_mut()
            .and_then(|response| response.continue_held_candidate(sample))
        {
            self.request_interruption_evidence(request);
            return Ok(());
        }
        self.reject_candidate("speech_resumed").await?;
        if let Some(response) = &mut self.response {
            self.next_candidate = self.next_candidate.checked_add(1).ok_or_else(|| {
                Status::resource_exhausted("interruption candidate identity exhausted")
            })?;
            let request = EvidenceRequest {
                speech_start: sample,
                candidate_id: self.next_candidate,
            };
            if response.begin_candidate(request) {
                let id = response.id.clone();
                self.request_interruption_evidence(request);
                self.emit(Event::AudioSuspend(wire::ConversationAudioSuspend {
                    response_id: id.response,
                    generation_id: id.generation,
                    candidate_id: request.candidate_id,
                }))
                .await?;
            }
        } else {
            self.transition(State::Listening).await?;
        }
        Ok(())
    }

    fn request_interruption_evidence(&self, request: EvidenceRequest) {
        if self.settings.partial_interrupts {
            self.evidence.request(Some(request));
        }
    }

    async fn offer_preview(&mut self, id: u64, segment: TranscriptSegment) -> Result<(), Status> {
        if self.response.is_some() || self.turn.retired_reply.is_some() {
            return Ok(());
        }
        self.revoke_preview().await?;
        let event = Event::TurnPreview(wire::ConversationTurnPreview {
            preview_id: id,
            transcript: segment.text.trim().to_owned(),
            start_ms: milliseconds(segment.start_sample),
            end_ms: milliseconds(segment.end_sample),
        });
        match self.output.try_send(event) {
            Ok(()) => {
                self.turn.preview = Some(TurnPreview {
                    id,
                    end_sample: segment.end_sample,
                });
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(_)) => Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(Status::cancelled("conversation client disconnected"))
            }
        }
    }

    async fn revoke_preview(&mut self) -> Result<(), Status> {
        if let Some(preview) = self.turn.preview.take() {
            self.emit(Event::TurnPreviewRevoked(
                wire::ConversationTurnPreviewRevoked {
                    preview_id: preview.id,
                },
            ))
            .await?;
        }
        Ok(())
    }

    async fn finish_turn(&mut self, end_sample: u64) -> Result<(), Status> {
        if self.response.is_some()
            || self.turn.retired_reply.is_some()
            || self.turn.text.is_empty()
            || self
                .turn
                .preview
                .is_some_and(|preview| preview.end_sample != end_sample)
        {
            self.revoke_preview().await?;
        }
        let turn = std::mem::take(&mut self.turn);
        if let Some(response) = &self.response {
            if response.candidate.is_some() && response.has_evidence(&turn.text) {
                self.confirm_interruption(&turn.text).await?;
            } else {
                self.reject_candidate(if turn.text.is_empty() {
                    "empty_transcript"
                } else {
                    "insufficient_transcript_evidence"
                })
                .await?;
                return Ok(());
            }
        }
        if turn
            .retired_reply
            .as_ref()
            .is_some_and(|reply| !response::strong_non_echo(&turn.text, reply))
        {
            return self.transition(State::Idle).await;
        }
        if turn.text.is_empty() {
            return self.transition(State::Idle).await;
        }
        self.flush_spoken_history().await?;
        let final_text = wire::ConversationTranscriptDone {
            transcript: turn.text,
            language: self.settings.language.clone(),
            words: turn.words.into_iter().map(Word::into_wire).collect(),
            start_ms: milliseconds(turn.first_sample.unwrap_or(end_sample)),
            end_ms: milliseconds(end_sample),
            eou_probability: turn.probability,
            preview_id: turn.preview.map(|preview| preview.id),
            ..Default::default()
        };
        let capture_context = self.settings.recognition.capture_context;
        if let Some(older) = self.pending_transcript.take() {
            let transcript = older.into_unenriched();
            self.publish_final_transcript(transcript).await?;
        }
        let context = self
            .vox
            .speech_context
            .as_ref()
            .filter(|_| capture_context)
            .map(|analyzer| analyzer.submit_live(turn.context_audio));
        if self.vox.annotation.is_none() && !capture_context {
            return self.publish_final_transcript(final_text).await;
        }
        self.pending_transcript = Some(PendingTranscript::new(
            self.vox.clone(),
            final_text,
            context,
            capture_context,
        ));
        Ok(())
    }

    async fn publish_final_transcript(
        &mut self,
        final_text: wire::ConversationTranscriptDone,
    ) -> Result<(), Status> {
        self.emit(Event::TranscriptDone(final_text)).await?;
        if !self.turn.is_in_progress() && self.response.is_none() {
            self.transition(State::Thinking).await?;
        }
        Ok(())
    }

    async fn confirm_interruption(&mut self, transcript: &str) -> Result<(), Status> {
        let Some(response) = &self.response else {
            return Ok(());
        };
        let id = response.id.clone();
        self.emit(Event::InterruptionDetected(
            wire::ConversationInterruptionDetected {
                response_id: id.response,
                generation_id: id.generation,
                partial_transcript: transcript.into(),
                vad_active_ms: self.vad_active_ms(),
            },
        ))
        .await?;
        self.terminate("interrupted", "").await?;
        self.transition(State::Interrupted).await
    }

    fn vad_active_ms(&self) -> u32 {
        self.response
            .as_ref()
            .and_then(|response| response.candidate.as_ref())
            .map_or(0, |candidate| candidate.speech_duration_ms(Instant::now()))
    }

    async fn resume_candidate_audio(&mut self) -> Result<(), Status> {
        let Some(response) = &mut self.response else {
            return Ok(());
        };
        let Some(candidate_id) = response.release_hold() else {
            return Ok(());
        };
        let id = response.id.clone();
        self.emit(Event::AudioResume(wire::ConversationAudioResume {
            response_id: id.response,
            generation_id: id.generation,
            candidate_id,
        }))
        .await
    }

    async fn reject_candidate(&mut self, reason: &str) -> Result<(), Status> {
        let elapsed = self.vad_active_ms();
        self.resume_candidate_audio().await?;
        let Some(response) = self
            .response
            .as_mut()
            .filter(|response| response.candidate.is_some())
        else {
            return Ok(());
        };
        response.candidate = None;
        self.evidence.request(None);
        let id = response.id.clone();
        self.emit(Event::InterruptionFalsePositive(
            wire::ConversationInterruptionFalsePositive {
                response_id: id.response,
                generation_id: id.generation,
                vad_active_ms: elapsed,
                reason: reason.into(),
                partial_transcript: String::new(),
            },
        ))
        .await
    }

    async fn audio(&mut self, event: ResponseEvent) -> Result<(), Status> {
        let Some(response) = self
            .response
            .as_mut()
            .filter(|response| response.id == event.id)
        else {
            return Ok(());
        };
        match event.output {
            Output::SpanStarted(text) => {
                if let Some(playout) = &self.playout {
                    playout.start_span(&response.id.response, text);
                }
                Ok(())
            }
            Output::Audio(pcm) => match response.encode_audio(pcm) {
                Ok(Some(audio)) => self.emit_audio(audio).await,
                Ok(None) => Ok(()),
                Err(error) => self.fail_response(error).await,
            },
            Output::SpanSized(through_sample) => {
                if let Some(playout) = &self.playout {
                    playout.size_span(
                        &response.id.response,
                        response.playout_boundary(through_sample),
                    );
                }
                Ok(())
            }
            Output::Done => {
                let tail = match response.flush_audio() {
                    Ok(tail) => tail,
                    Err(error) => return self.fail_response(error).await,
                };
                response.synthesis_done = true;
                if let Some(tail) = tail {
                    self.emit_audio(tail).await?;
                }
                Ok(())
            }
            Output::Failed(error) => self.fail_response(&error).await,
        }
    }

    async fn emit_audio(&mut self, audio: wire::ConversationAudioDelta) -> Result<(), Status> {
        let samples = audio.audio.len() / std::mem::size_of::<i16>();
        self.transition(State::Speaking).await?;
        self.emit(Event::AudioDelta(audio)).await?;
        if let Some(response) = &mut self.response {
            response.audio_sent(samples, Instant::now());
        }
        Ok(())
    }

    async fn finish_response(&mut self) -> Result<(), Status> {
        let Some(mut response) = self.response.take() else {
            return Ok(());
        };
        self.evidence.request(None);
        if response.candidate.is_some() {
            if let Some(reference) = response.take_echo_reference() {
                self.turn.retired_reply = Some(reference);
            }
        }
        let id = response.id.clone();
        if let Some(playout) = &self.playout {
            playout.clear_and_snapshot(&id.response);
        }
        self.transition(self.turn.idle_state()).await?;
        self.emit(Event::ResponseDone(wire::ConversationResponseDone {
            response_id: id.response,
            generation_id: id.generation,
        }))
        .await
    }

    async fn fail_response(&mut self, message: &str) -> Result<(), Status> {
        let generation = self
            .response
            .as_ref()
            .map(|response| response.id.generation.clone())
            .unwrap_or_default();
        self.terminate("response_failed", "").await?;
        self.transition(self.turn.idle_state()).await?;
        self.error("response_failed", message, &generation).await
    }

    async fn terminate(&mut self, reason: &str, replacement: &str) -> Result<(), Status> {
        let Some(response) = self.response.take() else {
            return Ok(());
        };
        let id = response.id.clone();
        let snapshot = self
            .playout
            .as_ref()
            .and_then(|playout| playout.clear_and_snapshot(&id.response));
        drop(response);
        self.evidence.request(None);
        for event in cancellation_events(&id, reason, replacement) {
            self.emit(event).await?;
        }
        self.flush_spoken_history().await?;
        match Resolution::start(id, snapshot, self.vox.stt.clone()) {
            Resolution::Ready(spoken) => self.emit(Event::ResponseSpokenText(spoken)).await?,
            Resolution::Pending(pending) => self.spoken = Some(pending),
        }
        Ok(())
    }

    async fn flush_spoken_history(&mut self) -> Result<(), Status> {
        if let Some(pending) = self.spoken.take() {
            self.emit(Event::ResponseSpokenText(pending.without_waiting()))
                .await?;
        }
        Ok(())
    }

    fn matches_generation(&self, generation: &str) -> bool {
        self.response.as_ref().is_some_and(|response| {
            generation.is_empty()
                || response.id.generation == generation
                || (response.id.generation.is_empty() && response.id.response == generation)
        })
    }

    async fn no_match(&self, generation: &str) -> Result<(), Status> {
        if generation.is_empty() {
            self.error("command_invalid", "no active response", generation)
                .await
        } else {
            self.error(
                "response_stale_generation",
                "stale response generation",
                generation,
            )
            .await
        }
    }

    async fn transition(&mut self, next: State) -> Result<(), Status> {
        if self.state == next {
            return Ok(());
        }
        let previous = std::mem::replace(&mut self.state, next);
        self.emit(Event::StateChanged(wire::ConversationStateChanged {
            state: next.name().into(),
            previous_state: previous.name().into(),
        }))
        .await
    }

    async fn error(&self, code: &str, message: &str, generation: &str) -> Result<(), Status> {
        self.emit(command_error(code, message, generation)).await
    }

    async fn emit(&self, event: Event) -> Result<(), Status> {
        publish(&self.output, event).await
    }
}

struct AudioFeed {
    input: Option<mpsc::Sender<Vec<i16>>>,
    worker: JoinHandle<()>,
}

impl AudioFeed {
    fn new(mut input: LiveInput) -> Self {
        let (sender, mut receiver) = mpsc::channel::<Vec<i16>>(8);
        let worker = tokio::spawn(async move {
            while let Some(pcm) = receiver.recv().await {
                if input.send_pcm16(&pcm).await.is_err() {
                    return;
                }
            }
            let _ = input.finish().await;
        });
        Self {
            input: Some(sender),
            worker,
        }
    }

    fn decode_packet(
        packet: wire::ConversationAudioAppend,
        sample_rate: u32,
    ) -> Result<Vec<i16>, &'static str> {
        if packet.sample_rate != 0 && packet.sample_rate != sample_rate {
            return Err("PCM sample rate must match session_update");
        }
        if packet.pcm16.is_empty()
            || packet.pcm16.len() % 2 != 0
            || packet.pcm16.len() > sample_rate as usize * 2 / 5
        {
            return Err("expected a complete PCM16 packet of at most 200 ms");
        }
        Ok(packet
            .pcm16
            .chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]]))
            .collect())
    }

    async fn flush_pending(&self, pending: &mut Option<Vec<i16>>) -> Result<(), Status> {
        let sender = self
            .input
            .as_ref()
            .ok_or_else(|| Status::unavailable("conversation PCM input is closed"))?;
        let slot = sender
            .reserve()
            .await
            .map_err(|_| Status::unavailable("conversation PCM input is closed"))?;
        if let Some(pcm) = pending.take() {
            slot.send(pcm);
        }
        Ok(())
    }

    fn finish(&mut self) {
        self.input.take();
    }
}

impl Drop for AudioFeed {
    fn drop(&mut self) {
        self.worker.abort();
    }
}

#[derive(Default)]
struct TurnText {
    text: String,
    words: Vec<Word>,
    speech_start: Option<u64>,
    first_sample: Option<u64>,
    probability: Option<f32>,
    retired_reply: Option<String>,
    preview: Option<TurnPreview>,
    context_audio: Option<vox_stt::ContextAudio>,
}

struct PendingTranscript {
    final_text: wire::ConversationTranscriptDone,
    capture_context: bool,
    analysis: SyncWrapper<Pin<Box<dyn Future<Output = LiveMetadata> + Send>>>,
}

impl PendingTranscript {
    fn new(
        vox: Arc<Vox>,
        final_text: wire::ConversationTranscriptDone,
        context: Option<speech_context::Pending>,
        capture_context: bool,
    ) -> Self {
        let text = final_text.transcript.clone();
        let language = final_text.language.clone();
        let deadline = Instant::now() + LIVE_METADATA_BUDGET;
        let analysis: Pin<Box<dyn Future<Output = LiveMetadata> + Send>> = Box::pin(async move {
            vox.live_metadata(&text, &language, context, capture_context, deadline)
                .await
        });
        Self {
            final_text,
            capture_context,
            analysis: SyncWrapper::new(analysis),
        }
    }

    async fn ready(transcript: Option<&mut Self>) -> LiveMetadata {
        let Some(transcript) = transcript else {
            return pending().await;
        };
        transcript.analysis.get_mut().as_mut().await
    }

    fn into_unenriched(self) -> wire::ConversationTranscriptDone {
        let metadata = LiveMetadata::unavailable(self.capture_context);
        self.finish(metadata)
    }

    fn finish(self, metadata: LiveMetadata) -> wire::ConversationTranscriptDone {
        let mut transcript = self.final_text;
        transcript.entities = metadata
            .annotation
            .entities
            .into_iter()
            .map(Into::into)
            .collect();
        transcript.topics = metadata.annotation.topics;
        transcript.speech_context = metadata.context;
        transcript
    }
}
#[derive(Clone, Copy)]
struct TurnPreview {
    id: u64,
    end_sample: u64,
}

impl TurnText {
    fn is_in_progress(&self) -> bool {
        self.speech_start.is_some()
    }

    fn idle_state(&self) -> State {
        if self.is_in_progress() {
            State::Listening
        } else {
            State::Idle
        }
    }

    fn append(&mut self, segment: TranscriptSegment) -> Result<(), Status> {
        let text = segment.text.trim();
        if text.is_empty() {
            return Ok(());
        }
        if self.text.len() + text.len() + 1 > MAX_TRANSCRIPT_BYTES {
            return Err(Status::resource_exhausted("turn transcript limit exceeded"));
        }
        if self.words.len().saturating_add(segment.words.len()) > MAX_TIMED_WORDS {
            return Err(Status::resource_exhausted(
                "turn word timestamp limit exceeded",
            ));
        }
        if !self.text.is_empty() {
            self.text.push(' ');
        }
        self.first_sample.get_or_insert(segment.start_sample);
        self.text.push_str(text);
        self.words.extend(
            segment
                .words
                .into_iter()
                .map(|word| Word::from_samples(word, 0)),
        );
        Ok(())
    }
}

fn cancellation_events(id: &Identity, reason: &str, replacement: &str) -> [Event; 2] {
    [
        Event::AudioClear(wire::ConversationAudioClear {
            response_id: id.response.clone(),
            generation_id: id.generation.clone(),
            reason: reason.into(),
            superseded_by_generation_id: replacement.into(),
        }),
        Event::ResponseCancelled(wire::ConversationResponseCancelled {
            response_id: id.response.clone(),
            generation_id: id.generation.clone(),
            reason: reason.into(),
            superseded_by_generation_id: replacement.into(),
        }),
    ]
}

/// Resolves the voice and settings a `session.update` asks for.
async fn configure(
    vox: &Vox,
    update: wire::ConversationSessionUpdate,
) -> Result<(SessionVoice, Settings), Status> {
    vox.select_requested_model(&update.stt_model, Kind::Stt)
        .map_err(model_selection_status)?;
    let tts_model = vox
        .select_requested_model(&update.tts_model, Kind::Tts)
        .map_err(model_selection_status)?;
    let voice = vox
        .tts
        .session_voice(tts_model, &update.voice, &update.language)
        .await
        .map_err(|error| match error {
            vox_tts::Error::Busy => Status::resource_exhausted(error.to_string()),
            vox_tts::Error::Model(_) => Status::unavailable(error.to_string()),
            _ => Status::invalid_argument(error.to_string()),
        })?;
    let settings = Settings::from_update(update).map_err(Status::invalid_argument)?;
    Ok((voice, settings))
}

/// Whether a configuration failure is the client's to correct with another
/// `session.update`, rather than a capacity or engine failure.
fn rejects_configuration(status: &Status) -> bool {
    matches!(
        status.code(),
        tonic::Code::InvalidArgument | tonic::Code::NotFound
    )
}

/// Waits for the client's next `session.update`, answering every other
/// command with `command_invalid` and ignoring audio sent before the
/// conversation is configured. Returns `None` when the client closes.
async fn next_session_update(
    commands: &mut mpsc::Receiver<Option<Command>>,
    output: &Sink,
) -> Result<Option<wire::ConversationSessionUpdate>, Status> {
    while let Some(command) = commands.recv().await {
        match command {
            Some(Command::SessionUpdate(update)) => return Ok(Some(update)),
            Some(Command::AudioAppend(_)) => (),
            command => {
                let generation = command.as_ref().map_or("", command_generation);
                publish(
                    output,
                    command_error("command_invalid", "Send session.update first", generation),
                )
                .await?;
            }
        }
    }
    Ok(None)
}

/// The response generation a command refers to, or `""` for commands that
/// refer to none.
pub(crate) fn command_generation(command: &Command) -> &str {
    match command {
        Command::ResponseStart(command) => &command.generation_id,
        Command::ResponseDelta(command) => &command.generation_id,
        Command::ResponseCommit(command) => &command.generation_id,
        Command::ResponseCancel(command) => &command.generation_id,
        Command::ResponseReplaceText(_) | Command::SessionUpdate(_) | Command::AudioAppend(_) => "",
    }
}

/// A conversation `error` event; every code except `session_failed` is recoverable.
pub(crate) fn command_error(code: &str, message: &str, generation: &str) -> Event {
    Event::Error(wire::ConversationError {
        code: code.into(),
        message: message.into(),
        recoverable: code != "session_failed",
        generation_id: generation.into(),
    })
}

async fn publish(output: &Sink, event: Event) -> Result<(), Status> {
    timeout(OUTPUT_DEADLINE, output.send(event))
        .await
        .map_err(|_| Status::resource_exhausted("conversation output stalled"))?
        .map_err(|_| Status::cancelled("conversation client disconnected"))
}

async fn wait_deadline(deadline: Option<Instant>) {
    if let Some(deadline) = deadline {
        sleep_until(deadline).await;
    } else {
        pending::<()>().await;
    }
}

async fn wait_for_response_playout(
    deadline: Option<Instant>,
    playout: Option<&dyn OutputPlayout>,
    response: Option<&(String, u32)>,
) {
    wait_deadline(deadline).await;
    if let (Some(playout), Some((response, sequence))) = (playout, response) {
        playout.drained(response, *sequence).await;
    }
}

async fn receive_audio(
    deadline: Option<Instant>,
    audio: &mut mpsc::Receiver<ResponseEvent>,
) -> Option<ResponseEvent> {
    wait_deadline(deadline).await;
    audio.recv().await
}

fn milliseconds(sample: u64) -> u32 {
    (sample.saturating_mul(1000) / u64::from(SAMPLE_RATE)).min(u64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn commands_before_configuration_are_rejected_until_the_next_session_update() {
        let (commands, mut input) = mpsc::channel(8);
        let (output, mut events) = mpsc::channel(8);
        commands
            .send(Some(Command::ResponseStart(
                wire::ConversationResponseStart {
                    generation_id: "g1".into(),
                    ..Default::default()
                },
            )))
            .await
            .unwrap();
        commands
            .send(Some(Command::AudioAppend(Default::default())))
            .await
            .unwrap();
        commands
            .send(Some(Command::SessionUpdate(
                wire::ConversationSessionUpdate {
                    turn_profile: "headset".into(),
                    ..Default::default()
                },
            )))
            .await
            .unwrap();
        let update = next_session_update(&mut input, &output)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(update.turn_profile, "headset");
        let Some(Event::Error(error)) = events.recv().await else {
            panic!("expected one command error");
        };
        assert_eq!(
            (
                error.code.as_str(),
                error.generation_id.as_str(),
                error.recoverable
            ),
            ("command_invalid", "g1", true)
        );
        assert!(events.try_recv().is_err());
        drop(commands);
        assert!(next_session_update(&mut input, &output)
            .await
            .unwrap()
            .is_none());
    }

    #[test]
    fn only_client_configuration_mistakes_wait_for_another_session_update() {
        assert!(rejects_configuration(&Status::invalid_argument("profile")));
        assert!(rejects_configuration(&Status::not_found("model")));
        assert!(!rejects_configuration(&Status::resource_exhausted("busy")));
        assert!(!rejects_configuration(&Status::unavailable("engine")));
    }

    #[tokio::test]
    async fn taking_an_older_pending_final_does_not_wait_for_annotation_or_invent_it() {
        for capture_context in [false, true] {
            let transcript = PendingTranscript {
                final_text: wire::ConversationTranscriptDone {
                    transcript: "Keep the original turn.".into(),
                    language: "en".into(),
                    preview_id: Some(5),
                    ..Default::default()
                },
                capture_context,
                analysis: SyncWrapper::new(Box::pin(async {
                    panic!("discarded analysis must not be polled")
                })),
            }
            .into_unenriched();
            assert_eq!(transcript.transcript, "Keep the original turn.");
            assert_eq!(transcript.preview_id, Some(5));
            assert!(transcript.entities.is_empty() && transcript.topics.is_empty());
            assert_eq!(transcript.speech_context.map(crate::grpc::struct_json), capture_context.then(|| serde_json::json!({"schema_version":2,"status":"failed","unavailable":["speaker","sounds"]})));
        }
    }

    #[test]
    fn supersede_clears_old_generation_before_cancellation_and_does_not_invent_playout() {
        let old = Identity {
            response: "r1".into(),
            generation: "g1".into(),
        };
        let [Event::AudioClear(clear), Event::ResponseCancelled(cancelled)] =
            cancellation_events(&old, "superseded", "g2")
        else {
            panic!("wrong cancellation sequence");
        };
        assert_eq!(clear.generation_id, "g1");
        assert_eq!(clear.superseded_by_generation_id, "g2");
        assert_eq!(cancelled.response_id, clear.response_id);
        assert_eq!(cancelled.reason, "superseded");
        let spoken = spoken_history::unavailable(old);
        assert_eq!(spoken.response_id, clear.response_id);
        assert_eq!(spoken.partial_status, "playout_unavailable");
        assert!(spoken.spoken_text.is_empty());
    }

    #[test]
    fn committed_segments_join_without_promoting_evidence_to_the_final() {
        let mut turn = TurnText::default();
        for (text, start, end) in [("", 60, 120), (" first ", 120, 200), ("second", 210, 230)] {
            turn.append(TranscriptSegment {
                text: text.into(),
                start_sample: start,
                end_sample: end,
                words: vec![vox_stt::TranscriptWord {
                    text: text.trim().into(),
                    start_sample: start,
                    end_sample: end,
                }],
            })
            .unwrap();
        }
        assert_eq!(turn.text, "first second");
        assert_eq!(turn.first_sample, Some(120));
        let words: Vec<_> = turn.words.into_iter().map(Word::into_wire).collect();
        assert_eq!(words.len(), 2);
        assert_eq!(
            (words[0].word.as_str(), words[0].start_ms, words[0].end_ms),
            ("first", 7, 12)
        );
        assert_eq!(
            (words[1].word.as_str(), words[1].start_ms, words[1].end_ms),
            ("second", 13, 14)
        );
    }

    #[test]
    fn oversized_word_timings_fail_before_changing_turn_text() {
        let word = vox_stt::TranscriptWord {
            text: "word".into(),
            start_sample: 0,
            end_sample: 320,
        };
        let mut turn = TurnText::default();
        let error = turn
            .append(TranscriptSegment {
                text: "word".into(),
                start_sample: 0,
                end_sample: 320,
                words: vec![word; MAX_TIMED_WORDS + 1],
            })
            .unwrap_err();
        assert_eq!(error.code(), tonic::Code::ResourceExhausted);
        assert!(turn.text.is_empty() && turn.words.is_empty());
    }

    #[test]
    fn stopping_assistant_audio_does_not_close_the_users_uncommitted_turn() {
        let mut turn = TurnText {
            speech_start: Some(512),
            ..Default::default()
        };
        assert!(turn.is_in_progress());
        assert!(matches!(turn.idle_state(), State::Listening));
        let _completed = std::mem::take(&mut turn);
        assert!(!turn.is_in_progress());
        assert!(matches!(turn.idle_state(), State::Idle));
    }
}
