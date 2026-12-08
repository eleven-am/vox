use std::{env, fs::File, io::Write, path::PathBuf, sync::Arc, time::Duration};

use tokio::{
    sync::mpsc,
    time::{sleep_until, timeout, Instant},
};
use tokio_stream::wrappers::ReceiverStream;
use vox::grpc::{
    serve_listener,
    wire::{
        self, conversation_service_client::ConversationServiceClient,
        converse_client_message::Msg as Command, converse_server_message::Msg as Reply,
    },
};
use vox::Vox;
use vox_stt::{EndpointModels, LiveEvent, LiveFormat, LiveSession, SAMPLE_RATE};
use vox_tts::{Event, Request, Usage, Voice};

#[path = "live_grpc/metrics.rs"]
mod grpc_metrics;
#[path = "live_grpc/preview_agent.rs"]
mod preview_agent;

const EXPECTED: &str =
    "ask not what your country can do for you ask what you can do for your country";
const LIVE_ACCEPTANCE_TIMEOUT: Duration = Duration::from_secs(1_650);
const LIFECYCLE_SMOKE_TIMEOUT: Duration = Duration::from_secs(60);

#[cfg(feature = "multilingual-endpoint")]
fn transcript_completion_model() -> vox_stt::TranscriptCompletion {
    let path = env::var_os("VOX_TRANSCRIPT_COMPLETION_MODEL")
        .map(PathBuf::from)
        .expect("missing multilingual endpoint model");
    vox_stt::TranscriptCompletion::load(&path).unwrap()
}

#[tokio::test]
#[ignore = "requires the pinned public Namo ONNX model and tokenizer"]
#[cfg(feature = "multilingual-endpoint")]
async fn multilingual_model_scores_transcripts() {
    let model = transcript_completion_model();
    for (complete, incomplete) in [
        ("That works for me.", "The important thing is that"),
        ("Oui, je peux venir demain.", "Je voulais savoir si tu"),
        ("Por favor, envíame un mensaje.", "Me gustaría saber si la"),
    ] {
        let complete_score = model.score(complete.to_owned()).await.unwrap();
        let incomplete_score = model.score(incomplete.to_owned()).await.unwrap();
        assert!(
            complete_score > incomplete_score,
            "{complete:?}={complete_score} {incomplete:?}={incomplete_score}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires isolated NVIDIA CUDA and pinned public model/fixture files"]
async fn grpc_final_then_interruption_clears_reply_and_accepts_replacement() {
    let (stt, tts, speech) = settings();
    let pcm = to_pcm(&speech);
    let model =
        PathBuf::from(env::var_os("VOX_SMART_TURN_TEST_ONNX").expect("missing Smart Turn ONNX"));
    let model = vox_stt::SmartTurn::load(&model).unwrap();
    model.warm().await.unwrap();
    let mode = env::var("VOX_ENDPOINT_REPLAY_ARM").unwrap_or_else(|_| "guard".into());
    let models = match mode.as_str() {
        "guard" => EndpointModels::Acoustic(model.clone()),
        #[cfg(feature = "multilingual-endpoint")]
        "multilingual" => {
            let transcript = transcript_completion_model();
            transcript.score("Warm up.".into()).await.unwrap();
            EndpointModels::Multilingual {
                acoustic: model.clone(),
                transcript,
            }
        }
        _ => panic!("unknown endpoint replay arm: {mode}"),
    };
    let vox = Arc::new(Vox::start(stt, tts).unwrap());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(serve_listener(vox.clone(), models, listener, None));
    timeout(LIVE_ACCEPTANCE_TIMEOUT, async {
        let mut client = ConversationServiceClient::connect(format!("http://{address}"))
            .await
            .unwrap();
        let fixtures = env::var_os("VOX_LIVE_GRPC_FIXTURES").map(PathBuf::from);
        if fixtures.is_some() {
            grpc_metrics::check_synthesis(&mut client, &vox).await;
        }
        timeout(
            LIFECYCLE_SMOKE_TIMEOUT,
            check_conversation_lifecycle(&mut client, &vox, &pcm),
        )
        .await
        .expect("gRPC interruption, replacement, or disconnect did not finish");
        if let Some(fixtures) = fixtures {
            let failures = grpc_metrics::run(&mut client, &fixtures, &vox, &model).await;
            let holdout = grpc_metrics::endpoint_holdout(
                &mut client,
                &fixtures,
                &vox,
                mode == "multilingual",
            )
            .await;
            let preview = preview_agent::check(&mut client, &fixtures).await;
            assert!(
                failures.cutoffs == 0
                    && failures.missing_finals == 0
                    && failures.duplicate_finals == 0
                    && failures.transcript_regressions.is_empty()
                    && failures.continuation_failures.is_empty()
                    && failures.reaction_failures.is_empty()
                    && failures.multilingual_failures.is_empty()
                    && failures.resumed_replies.is_empty()
                    && preview,
                "{} final transcript cutoffs; {} missing finals; {} duplicate finals; \
                 transcript regressions: {:?}; \
                 continuation checks failed: {:?}; reaction checks failed for pauses (ms): {:?}; \
                 multilingual endpoint checks failed: {:?}; \
                 replies resumed during real interruptions: {:?}; preview lifecycle passed: {preview}",
                failures.cutoffs,
                failures.missing_finals,
                failures.duplicate_finals,
                failures.transcript_regressions,
                failures.continuation_failures,
                failures.reaction_failures,
                failures.multilingual_failures,
                failures.resumed_replies
            );
            if mode == "multilingual" {
                assert!(holdout, "multilingual endpoint did not meet its held-out latency and cutoff gates");
            }
        }
    })
    .await
    .expect("gRPC live acceptance exceeded its replay deadline");
    server.abort();
    vox.shutdown();
}

async fn check_conversation_lifecycle(
    client: &mut ConversationServiceClient<tonic::transport::Channel>,
    vox: &Vox,
    pcm: &[i16],
) {
    let (commands, requests) = mpsc::channel(2);
    send_command(
        &commands,
        Command::SessionUpdate(wire::ConversationSessionUpdate::default()),
    )
    .await;
    let mut replies = client
        .converse(ReceiverStream::new(requests))
        .await
        .unwrap()
        .into_inner();
    let Reply::SessionCreated(session) = next_reply(&mut replies).await else {
        panic!("missing session creation");
    };
    assert!(!session.turn_previews);

    let ((), initial) = tokio::join!(send_live_clip(&commands, pcm), final_text(&mut replies));
    assert_eq!(normalize(&initial), EXPECTED);

    start_reply(
        &commands,
        "g1",
        "This is the original assistant response. ".repeat(20),
    )
    .await;
    let old_response = loop {
        if let Reply::AudioDelta(audio) = next_reply(&mut replies).await {
            assert_eq!(audio.sample_rate, SAMPLE_RATE);
            break audio.response_id;
        }
    };
    let response = old_response.as_str();
    let read = async {
        let mut suspended = false;
        let mut cleared = false;
        loop {
            match next_reply(&mut replies).await {
                Reply::AudioSuspend(event) if event.response_id == response => suspended = true,
                Reply::AudioClear(event) if event.response_id == response => {
                    assert!(suspended, "hard cancel without speculative hold");
                    assert_eq!(event.reason, "interrupted");
                    cleared = true;
                }
                Reply::AudioDelta(event) if event.response_id == response => {
                    assert!(!cleared, "audio from cleared response");
                }
                Reply::TranscriptDone(event) => {
                    assert!(
                        cleared,
                        "agent received the turn before the old response was cleared"
                    );
                    assert!(event.preview_id.is_none(), "previews are opt-in");
                    return event.transcript;
                }
                Reply::TurnPreview(_) | Reply::TurnPreviewRevoked(_) => {
                    panic!("preview event without opt-in")
                }
                _ => (),
            }
        }
    };
    let ((), interrupted) = tokio::join!(send_live_clip(&commands, pcm), read);
    assert_eq!(normalize(&interrupted), EXPECTED);

    start_reply(&commands, "g2", "This is the replacement.".into()).await;
    let mut heard_new_response = false;
    loop {
        match next_reply(&mut replies).await {
            Reply::AudioDelta(event) => {
                assert_ne!(event.response_id, response);
                heard_new_response = true;
            }
            Reply::ResponseDone(event) if event.generation_id == "g2" => break,
            Reply::TurnPreview(_) | Reply::TurnPreviewRevoked(_) => {
                panic!("preview event without opt-in")
            }
            _ => (),
        }
    }
    assert!(heard_new_response);
    println!("VOX_LIVE_GRPC {{\"kind\":\"same_call_replacement_passed\"}}");

    start_reply(&commands, "echo", format!("{EXPECTED}. ").repeat(12)).await;
    let echo_response = first_audio(&mut replies).await;
    let read = async {
        let mut candidate = None;
        let mut resumed = false;
        loop {
            match next_reply(&mut replies).await {
                Reply::AudioSuspend(event) if event.response_id == echo_response => {
                    assert!(candidate.replace(event.candidate_id).is_none());
                }
                Reply::AudioResume(event) if event.response_id == echo_response => {
                    assert_eq!(candidate, Some(event.candidate_id));
                    resumed = true;
                }
                Reply::AudioDelta(event) if event.response_id == echo_response => {
                    assert!(candidate.is_none() || resumed, "PCM crossed the hold");
                }
                Reply::AudioClear(event) if event.response_id == echo_response => {
                    panic!("assistant echo cleared its own reply");
                }
                Reply::TranscriptDone(_) => panic!("assistant echo reached the agent"),
                Reply::InterruptionFalsePositive(event) if event.response_id == echo_response => {
                    assert!(resumed, "false positive did not release its hold");
                    break;
                }
                _ => (),
            }
        }
    };
    tokio::join!(send_live_clip(&commands, pcm), read);

    send_command(
        &commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: "superseding".into(),
            supersedes_generation_id: "echo".into(),
            ..Default::default()
        }),
    )
    .await;
    let mut cleared = false;
    let replacement = loop {
        match next_reply(&mut replies).await {
            Reply::AudioClear(event) if event.response_id == echo_response => {
                assert_eq!(event.superseded_by_generation_id, "superseding");
                cleared = true;
            }
            Reply::AudioDelta(event) if event.response_id == echo_response => {
                assert!(!cleared, "audio from superseded response");
            }
            Reply::ResponseCreated(event) if event.generation_id == "superseding" => {
                assert!(cleared);
                break event.response_id;
            }
            _ => (),
        }
    };
    let wait_for_hold = async {
        loop {
            match next_reply(&mut replies).await {
                Reply::AudioSuspend(event) if event.response_id == replacement => break,
                Reply::AudioDelta(event) if event.response_id == echo_response => {
                    panic!("audio from superseded response");
                }
                _ => (),
            }
        }
    };
    tokio::select! {
        _ = wait_for_hold => (),
        _ = send_live_clip(&commands, pcm) => panic!("missing candidate before disconnect"),
    }
    drop(replies);
    drop(commands);
    timeout(Duration::from_secs(3), async {
        while vox.stt.load().live_sessions != 0 || vox.tts.load().replies != 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("disconnect retained admission");
    println!("VOX_LIVE_GRPC {{\"kind\":\"disconnect_while_held_passed\"}}");
}

async fn send_command(commands: &mpsc::Sender<wire::ConverseClientMessage>, command: Command) {
    commands
        .send(wire::ConverseClientMessage { msg: Some(command) })
        .await
        .unwrap();
}

async fn next_reply(stream: &mut tonic::Streaming<wire::ConverseServerMessage>) -> Reply {
    let reply = next_wire_reply(stream).await;
    if let Reply::Error(error) = &reply {
        panic!("{}: {}", error.code, error.message);
    }
    reply
}

async fn next_wire_reply(stream: &mut tonic::Streaming<wire::ConverseServerMessage>) -> Reply {
    stream.message().await.unwrap().unwrap().msg.unwrap()
}

async fn final_text(stream: &mut tonic::Streaming<wire::ConverseServerMessage>) -> String {
    loop {
        match next_reply(stream).await {
            Reply::TranscriptDone(event) => {
                assert!(event.preview_id.is_none(), "previews are opt-in");
                return event.transcript;
            }
            Reply::TurnPreview(_) | Reply::TurnPreviewRevoked(_) => {
                panic!("preview event without opt-in")
            }
            _ => (),
        }
    }
}

async fn first_audio(stream: &mut tonic::Streaming<wire::ConverseServerMessage>) -> String {
    loop {
        if let Reply::AudioDelta(event) = next_reply(stream).await {
            assert_eq!(event.sample_rate, SAMPLE_RATE);
            return event.response_id;
        }
    }
}

async fn send_live_clip(commands: &mpsc::Sender<wire::ConverseClientMessage>, pcm: &[i16]) {
    let origin = Instant::now();
    let trailing = vec![0; SAMPLE_RATE as usize * 5];
    for (index, packet) in pcm.chunks(320).chain(trailing.chunks(320)).enumerate() {
        sleep_until(origin + Duration::from_millis((index as u64 + 1) * 20)).await;
        send_command(
            commands,
            Command::AudioAppend(wire::ConversationAudioAppend {
                pcm16: packet
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect(),
                sample_rate: SAMPLE_RATE,
            }),
        )
        .await;
    }
}

async fn start_reply(
    commands: &mpsc::Sender<wire::ConverseClientMessage>,
    generation: &str,
    text: String,
) {
    let generation_id = generation.to_owned();
    send_command(
        commands,
        Command::ResponseStart(wire::ConversationResponseStart {
            generation_id: generation_id.clone(),
            ..Default::default()
        }),
    )
    .await;
    send_command(
        commands,
        Command::ResponseDelta(wire::ConversationResponseDelta {
            generation_id: generation_id.clone(),
            delta: text,
            ..Default::default()
        }),
    )
    .await;
    send_command(
        commands,
        Command::ResponseCommit(wire::ConversationResponseCommit { generation_id }),
    )
    .await;
}

fn normalize(text: &str) -> String {
    text.split_whitespace()
        .map(|word| {
            word.trim_matches(|symbol: char| symbol.is_ascii_punctuation())
                .to_ascii_lowercase()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn settings() -> (vox_stt::Config, vox_tts::KokoroConfig, PathBuf) {
    let path = |name| PathBuf::from(env::var_os(name).unwrap_or_else(|| panic!("missing {name}")));
    let assets = path("VOX_STT_CUDA_TEST_ASSETS");
    let warmup = assets.join("source.wav");
    let workers = path("VOX_CUDA_TEST_BIN_DIR");
    let silero = env::var_os("VOX_LIVE_GRPC_SILERO")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../src/vox/streaming/assets/silero_vad.onnx")
        });
    (
        vox_stt::Config {
            cuda_worker: workers.join("vox-stt-cuda-worker"),
            cuda_device: 0,
            parakeet_directory: assets,
            silero_model: silero,
            cuda_warmup_wav: warmup.clone(),
            limits: vox_stt::Limits::default(),
        },
        vox_tts::KokoroConfig {
            cuda_worker: workers.join("vox-kokoro-cuda-worker"),
            cuda_device: 0,
            model_directory: path("VOX_KOKORO_CUDA_TEST_ASSETS"),
        },
        warmup,
    )
}

fn recording() -> File {
    let length = 20 * SAMPLE_RATE * 2;
    let mut wav = tempfile::tempfile().unwrap();
    wav.write_all(b"RIFF").unwrap();
    wav.write_all(&(length + 36).to_le_bytes()).unwrap();
    wav.write_all(b"WAVEfmt ").unwrap();
    wav.write_all(&[16, 0, 0, 0, 1, 0, 1, 0]).unwrap();
    wav.write_all(&SAMPLE_RATE.to_le_bytes()).unwrap();
    wav.write_all(&(SAMPLE_RATE * 2).to_le_bytes()).unwrap();
    wav.write_all(&[2, 0, 16, 0]).unwrap();
    wav.write_all(b"data").unwrap();
    wav.write_all(&length.to_le_bytes()).unwrap();
    wav.set_len(u64::from(length) + 44).unwrap();
    wav
}

fn to_pcm(speech: &PathBuf) -> Vec<i16> {
    let result = std::process::Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(speech)
        .args(["-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
        .output()
        .unwrap();
    assert!(result.status.success());
    assert!(!result.stdout.is_empty());
    result
        .stdout
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes(pair.try_into().unwrap()))
        .collect()
}

async fn speak(live: LiveSession, pcm: &[i16]) -> (String, Duration) {
    let LiveSession {
        mut input,
        mut output,
    } = live;
    let (last_frame, end_time) = tokio::sync::oneshot::channel();
    let (release_input, wait_for_final) = tokio::sync::oneshot::channel();
    let send = async {
        let origin = Instant::now();
        let mut delivered = 0;
        let trailing = vec![0; SAMPLE_RATE as usize * 2];
        for packet in pcm.chunks(320).chain(trailing.chunks(320)) {
            delivered += packet.len();
            sleep_until(
                origin + Duration::from_secs_f64(delivered as f64 / f64::from(SAMPLE_RATE)),
            )
            .await;
            input.send_pcm16(packet).await.unwrap();
        }
        last_frame
            .send(origin + Duration::from_secs_f64(pcm.len() as f64 / f64::from(SAMPLE_RATE)))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), wait_for_final)
            .await
            .expect("live final required without EOF")
            .unwrap();
        input.finish().await.unwrap();
    };
    let receive = async {
        let mut words = Vec::new();
        let mut completed = None;
        let mut release_input = Some(release_input);
        while let Some(event) = output.next_event().await.unwrap() {
            match event {
                LiveEvent::Transcript(segment) => {
                    assert!(completed.is_none(), "text after turn completion");
                    words.push(segment.text);
                }
                LiveEvent::UtteranceCompleted { .. } => {
                    assert!(completed.replace(Instant::now()).is_none());
                    release_input.take().unwrap().send(()).unwrap();
                }
                _ => (),
            }
        }
        let transcript = normalize(&words.join(" "));
        (
            transcript,
            completed
                .expect("missing live final")
                .checked_duration_since(end_time.await.unwrap())
                .expect("turn completed before fixture speech ended"),
        )
    };
    tokio::join!(send, receive).1
}

async fn synthesize(vox: &Vox, usage: Usage, text: String) -> Duration {
    let start = Instant::now();
    let mut stream = vox
        .tts
        .from_text(
            Request {
                usage,
                voice: Voice::Default,
                speed: 1.0,
                language: None,
            },
            text,
        )
        .unwrap();
    let mut first = None;
    let mut total = 0;
    let mut complete = false;
    while let Some(event) = stream.next_event().await.unwrap() {
        match event {
            Event::Audio(pcm) => {
                assert!(!complete);
                assert_eq!(pcm.sample_rate, 24_000);
                first.get_or_insert_with(|| start.elapsed());
                total += pcm.samples.len() as u64;
            }
            Event::Completed { samples } => {
                assert!(!complete);
                assert_eq!(samples, total);
                complete = true;
            }
        }
    }
    assert!(complete);
    first.expect("missing first PCM block")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires isolated NVIDIA CUDA and pinned public model/fixture files"]
async fn both_engines_share_cuda_under_recording_and_article_load() {
    let (stt, tts, speech) = settings();
    let pcm = to_pcm(&speech);
    let vox = Vox::start(stt, tts).unwrap();
    let live = LiveFormat {
        sample_rate: SAMPLE_RATE,
        channels: 1,
    };
    let sentence = "Kokoro can read numbers, names, and questions. Can you hear the difference?";
    for iteration in 0..5 {
        let (live_result, reply, article, recording) =
            tokio::time::timeout(Duration::from_secs(60), async {
                tokio::join!(
                    speak(vox.stt.open_live(live).unwrap(), &pcm),
                    synthesize(&vox, Usage::Reply, sentence.into()),
                    synthesize(&vox, Usage::Article, format!("{sentence} ").repeat(12)),
                    vox.stt.transcribe_recording(recording(), |_| Ok(())),
                )
            })
            .await
            .unwrap();
        assert_eq!(live_result.0, EXPECTED);
        assert_eq!(
            recording.unwrap().duration_samples,
            20 * u64::from(SAMPLE_RATE)
        );
        println!(
            "run={} stt_input_end_to_final_ms={:.1} reply_first_audio_ms={:.1} article_first_audio_ms={:.1}",
            iteration + 1,
            live_result.1.as_secs_f64() * 1000.0,
            reply.as_secs_f64() * 1000.0,
            article.as_secs_f64() * 1000.0,
        );
    }
    vox.shutdown();
}
