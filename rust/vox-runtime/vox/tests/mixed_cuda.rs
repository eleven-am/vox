use std::{
    env,
    fs::File,
    io::Write,
    path::PathBuf,
    time::Duration,
};

use tokio::time::{sleep_until, Instant};
use vox::Vox;
use vox_stt::{LiveEvent, LiveFormat, LiveSession, SAMPLE_RATE};
use vox_tts::{Event, Request, Usage, Voice};

const EXPECTED: &str =
    "ask not what your country can do for you ask what you can do for your country";

fn settings() -> (vox_stt::Config, vox_tts::KokoroConfig, PathBuf) {
    let path = |name| PathBuf::from(env::var_os(name).unwrap_or_else(|| panic!("missing {name}")));
    let assets = path("VOX_STT_CUDA_TEST_ASSETS");
    let warmup = assets.join("source.wav");
    let workers = path("VOX_CUDA_TEST_BIN_DIR");
    let silero = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../src/vox/streaming/assets/silero_vad.onnx");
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
            sleep_until(origin + Duration::from_secs_f64(delivered as f64 / f64::from(SAMPLE_RATE)))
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
            }
        }
        let transcript = words
            .join(" ")
            .split_whitespace()
            .map(|word| {
                word.trim_matches(|symbol: char| symbol.is_ascii_punctuation())
                    .to_ascii_lowercase()
            })
            .collect::<Vec<_>>()
            .join(" ");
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
