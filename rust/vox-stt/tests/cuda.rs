use std::{
    env,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};

use sherpa_onnx::{LinearResampler, Wave};
use tokio::time::{sleep_until, timeout, Instant};
use vox_stt::{Config, Error, Limits, LiveEvent, LiveFormat, LiveSession, Stt, SAMPLE_RATE};

const EXPECTED: &str =
    "ask not what your country can do for you ask what you can do for your country";

fn settings() -> (Config, PathBuf) {
    let assets =
        PathBuf::from(env::var_os("VOX_STT_CUDA_TEST_ASSETS").expect("Parakeet fixture directory"));
    let speech = assets.join("source.wav");
    (
        Config {
            cuda_worker: env::var_os("VOX_STT_CUDA_TEST_WORKER")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_vox-stt-cuda-worker"))),
            cuda_device: 0,
            parakeet_directory: assets,
            silero_model: env::var_os("VOX_STT_CUDA_TEST_SILERO")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../../src/vox/streaming/assets/silero_vad.onnx")
                }),
            cuda_warmup_wav: speech.clone(),
            limits: Limits {
                live_sessions: 2,
                ..Limits::default()
            },
        },
        speech,
    )
}

fn normalized_words(text: &str) -> String {
    text.split_whitespace()
        .map(|word| {
            word.trim_matches(|c: char| c.is_ascii_punctuation())
                .to_lowercase()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn pcm16(speech: &Path) -> Vec<i16> {
    let wave = Wave::read(speech.to_str().unwrap()).unwrap();
    let samples = if wave.sample_rate() == SAMPLE_RATE as i32 {
        wave.samples().to_vec()
    } else {
        LinearResampler::create(wave.sample_rate(), SAMPLE_RATE as i32)
            .unwrap()
            .resample(wave.samples(), true)
    };
    samples
        .into_iter()
        .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0) as i16)
        .collect()
}

fn speech_recording(pcm: &[i16], trailing_silence_samples: usize, repeats: usize) -> File {
    let block = pcm.len() + trailing_silence_samples;
    let length = u32::try_from(block * repeats * 2).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(36 + length).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&[16, 0, 0, 0, 1, 0, 1, 0]).unwrap();
    file.write_all(&SAMPLE_RATE.to_le_bytes()).unwrap();
    file.write_all(&(SAMPLE_RATE * 2).to_le_bytes()).unwrap();
    file.write_all(&[2, 0, 16, 0]).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&length.to_le_bytes()).unwrap();
    let silence = vec![0; trailing_silence_samples * 2];
    let utterance: Vec<u8> = pcm.iter().flat_map(|sample| sample.to_le_bytes()).collect();
    for _ in 0..repeats {
        file.write_all(&utterance).unwrap();
        file.write_all(&silence).unwrap();
    }
    file
}

async fn speak(session: LiveSession, samples: &[i16]) -> (String, u64) {
    let LiveSession {
        mut input,
        mut output,
    } = session;
    let send = async {
        for frame in samples.chunks(319) {
            input.send_pcm16(frame).await.unwrap();
        }
        input.finish().await.unwrap();
    };
    let receive = async {
        let mut words = Vec::new();
        let mut completed = None;
        while let Some(event) = output.next_event().await.unwrap() {
            match event {
                LiveEvent::Transcript(segment) => words.push(segment.text),
                LiveEvent::UtteranceCompleted { end_sample } => completed = Some(end_sample),
                _ => (),
            }
        }
        (
            words.join(" "),
            completed.expect("an utterance was completed"),
        )
    };
    tokio::join!(send, receive).1
}

fn split_at_quietest_frame(samples: &[i16]) -> usize {
    let start = samples.len() * 35 / 100;
    let end = samples.len() * 7 / 10;
    (start..end)
        .step_by(320)
        .min_by_key(|index| {
            samples[index - 320..index + 320]
                .iter()
                .map(|&sample| i64::from(sample).pow(2))
                .sum::<i64>()
        })
        .expect("public speech fixture must have a continuation")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires isolated NVIDIA CUDA and pinned public model/fixture"]
async fn resumed_speech_keeps_one_final_without_finishing_input() {
    let (config, speech) = settings();
    let stt = Stt::start(config).unwrap();
    let mut pcm = pcm16(&speech);
    let split = split_at_quietest_frame(&pcm);
    let pause = SAMPLE_RATE as usize * 7 / 10;
    pcm.splice(split..split, std::iter::repeat_n(0, pause));
    let last_audio = pcm.len();
    pcm.resize(last_audio + SAMPLE_RATE as usize * 2, 0);
    let LiveSession {
        mut input,
        mut output,
    } = stt
        .open_live(LiveFormat {
            sample_rate: SAMPLE_RATE,
            channels: 1,
        })
        .unwrap();
    let started = Instant::now();
    let last_audio_at = started + samples_duration(last_audio);
    let (completed, wait_for_final) = tokio::sync::oneshot::channel();
    let send = async {
        let mut delivered = 0;
        for frame in pcm.chunks(320) {
            delivered += frame.len();
            sleep_until(started + samples_duration(delivered)).await;
            input.send_pcm16(frame).await.unwrap();
        }
        timeout(Duration::from_secs(5), wait_for_final)
            .await
            .expect("no completion before EOF")
            .unwrap();
        input.finish().await.unwrap();
    };
    let receive = async {
        let mut words = Vec::new();
        let mut completion = Some(completed);
        while let Some(event) = output.next_event().await.unwrap() {
            match event {
                LiveEvent::Transcript(segment) => {
                    assert!(completion.is_some(), "text after turn completion");
                    words.push(segment.text);
                }
                LiveEvent::UtteranceCompleted { end_sample } => {
                    assert!(end_sample > (split + pause) as u64);
                    assert!(Instant::now() >= last_audio_at);
                    println!(
                        "resumed_speech_input_end_to_final_ms={:.1}",
                        last_audio_at.elapsed().as_secs_f64() * 1000.0
                    );
                    completion
                        .take()
                        .expect("second completion")
                        .send(())
                        .unwrap();
                }
                _ => (),
            }
        }
        assert!(completion.is_none());
        normalized_words(&words.join(" "))
    };
    let (_, transcript) = timeout(Duration::from_secs(30), async {
        tokio::join!(send, receive)
    })
    .await
    .unwrap();
    assert_eq!(transcript, EXPECTED);
    stt.shutdown();
}

fn samples_duration(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(SAMPLE_RATE))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires isolated NVIDIA CUDA and pinned public model/fixture"]
async fn two_live_sessions_and_long_recording_share_cuda_without_losing_final_text() {
    let (config, speech) = settings();
    let stt = Stt::start(config).unwrap();
    let pcm = pcm16(&speech);
    let audio_format = LiveFormat {
        sample_rate: SAMPLE_RATE,
        channels: 1,
    };
    let left = stt.open_live(audio_format).unwrap();
    let right = stt.open_live(audio_format).unwrap();
    assert!(matches!(stt.open_live(audio_format), Err(Error::Busy)));
    let file = speech_recording(&pcm, SAMPLE_RATE as usize, 16);
    let mut segments = Vec::new();
    let file_request = stt.transcribe_recording(file, false, |segment| {
        segments.push(segment);
        Ok(())
    });
    let (first, second, recording) = timeout(Duration::from_secs(120), async {
        tokio::join!(speak(left, &pcm), speak(right, &pcm), file_request)
    })
    .await
    .unwrap();
    let summary = recording.unwrap();
    for (text, end_sample) in [first, second] {
        assert_eq!(normalized_words(&text), EXPECTED);
        assert!(end_sample <= pcm.len() as u64);
    }
    assert_eq!(
        normalized_words(
            &segments
                .iter()
                .map(|segment| segment.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        ),
        [EXPECTED; 16].join(" ")
    );
    assert_eq!(summary.segments, segments.len() as u64);
    assert_eq!(stt.load().pending_samples, 0);
    assert_eq!(stt.load().live_sessions, 0);
    assert_eq!(stt.load().recordings, 0);
    let mut idle = stt.open_live(audio_format).unwrap();
    stt.shutdown();
    assert!(matches!(idle.output.next_event().await, Err(Error::Closed)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires isolated NVIDIA CUDA and pinned public model/fixture"]
async fn reused_worker_transcribes_varied_lengths_up_to_the_recording_window_limit() {
    let (config, speech) = settings();
    let stt = Stt::start(config).unwrap();
    let pcm = pcm16(&speech);
    let lengths =
        [5, 11, 6, 14, 8, 12, 9, 15, 7, 13, 10].map(|seconds| seconds * SAMPLE_RATE as usize);
    for (request, length) in lengths
        .into_iter()
        .cycle()
        .take(lengths.len() * 2)
        .chain(std::iter::once(pcm.len()))
        .enumerate()
    {
        let file = speech_recording(&pcm, length.checked_sub(pcm.len()).unwrap(), 1);
        let mut segments = Vec::new();
        let summary = stt
            .transcribe_recording(file, false, |segment| {
                segments.push(segment);
                Ok(())
            })
            .await
            .unwrap_or_else(|error| panic!("request {request}, {length} samples: {error}"));
        assert_eq!(summary.duration_samples, length as u64);
        assert_eq!(summary.segments, 1);
        let [segment] = segments.as_slice() else {
            panic!("request {request}, {length} samples did not produce one segment");
        };
        assert_eq!(
            normalized_words(&segment.text),
            EXPECTED,
            "request {request}, {length} samples"
        );
        assert_eq!(segment.start_sample, 0);
        assert_eq!(segment.end_sample, length as u64);
        let load = stt.load();
        assert_eq!(load.recordings, 0);
        assert!(load.available);
    }
    stt.shutdown();
}
