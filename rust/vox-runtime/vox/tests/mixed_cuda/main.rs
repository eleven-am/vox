//! Mixed CUDA acceptance: live gRPC conversations, and Parakeet with Kokoro sharing one GPU.

mod assets;
mod audio_fixture;
mod conversation_stream;
mod engine_load;
mod lifecycle;
mod live_grpc;
mod transcript_text;

use crate::assets::settings;
use crate::audio_fixture::{recording, to_pcm};
use crate::engine_load::{speak, synthesize};
use crate::lifecycle::check_conversation_lifecycle;
use live_grpc::{acceptance, multilingual_turns, preview_agent, synthesis_smoke};
use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::timeout;
use vox::grpc::serve_listener;
use vox::grpc::wire::conversation_service_client::ConversationServiceClient;
use vox::Vox;
use vox_stt::{LiveFormat, SAMPLE_RATE};
use vox_tts::Usage;

pub(crate) const EXPECTED: &str =
    "ask not what your country can do for you ask what you can do for your country";

const LIVE_ACCEPTANCE_TIMEOUT: Duration = Duration::from_secs(1_650);
const LIFECYCLE_SMOKE_TIMEOUT: Duration = Duration::from_secs(60);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires isolated NVIDIA CUDA and pinned public model/fixture files"]
async fn grpc_final_then_interruption_clears_reply_and_accepts_replacement() {
    let (stt, tts, speech) = settings();
    let pcm = to_pcm(&speech);
    let model =
        PathBuf::from(env::var_os("VOX_SMART_TURN_TEST_ONNX").expect("missing Smart Turn ONNX"));
    let model = vox_stt::SmartTurn::load(&model).unwrap();
    model.warm().await.unwrap();
    let mut vox = Vox::start(stt, tts, None).unwrap();
    if env::var_os("VOX_LIVE_GRPC_TRACE_EVIDENCE").is_some_and(|value| value == "1") {
        vox.trace_interruptions();
    }
    let vox = Arc::new(vox);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(serve_listener(
        vox.clone(),
        model.clone(),
        listener,
        vox::access::Access::open(),
    ));
    timeout(LIVE_ACCEPTANCE_TIMEOUT, async {
        let mut client = ConversationServiceClient::connect(format!("http://{address}"))
            .await
            .unwrap();
        let fixtures = env::var_os("VOX_LIVE_GRPC_FIXTURES").map(PathBuf::from);
        if fixtures.is_some() {
            synthesis_smoke::check_synthesis(&mut client, &vox).await;
        }
        timeout(
            LIFECYCLE_SMOKE_TIMEOUT,
            check_conversation_lifecycle(&mut client, &vox, &pcm),
        )
        .await
        .expect("gRPC interruption, replacement, or disconnect did not finish");
        if let Some(fixtures) = fixtures {
            let failures = acceptance::run(&mut client, &fixtures, &vox, &model).await;
            multilingual_turns::report_endpoint_holdout(&mut client, &fixtures, &vox).await;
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
        }
    })
    .await
    .expect("gRPC live acceptance exceeded its replay deadline");
    server.abort();
    vox.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires isolated NVIDIA CUDA and pinned public model/fixture files"]
async fn both_engines_share_cuda_under_recording_and_article_load() {
    let (stt, tts, speech) = settings();
    let pcm = to_pcm(&speech);
    let vox = Vox::start(stt, tts, None).unwrap();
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
                    vox.stt.transcribe_recording(recording(), false, |_| Ok(())),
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
    vox.shutdown().await;
}
