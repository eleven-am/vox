use std::{
    env,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};

use sherpa_onnx::{LinearResampler, Wave};
use vox_stt::{Config, Error, Limits, LiveEvent, LiveFormat, LiveSession, Stt, SAMPLE_RATE};

fn settings() -> (Config, PathBuf) {
    let assets =
        PathBuf::from(env::var_os("VOX_STT_CUDA_TEST_ASSETS").expect("Parakeet fixture directory"));
    let speech = assets.join("source.wav");
    (
        Config {
            cuda_worker: PathBuf::from(env!("CARGO_BIN_EXE_vox-stt-cuda-worker")),
            cuda_device: 0,
            parakeet_directory: assets,
            silero_model: Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../src/vox/streaming/assets/silero_vad.onnx"),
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

fn long_recording(pcm: &[i16]) -> File {
    let block = pcm.len() + SAMPLE_RATE as usize;
    let repeats = 16;
    let length = (block * repeats * 2) as u32;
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
    let silence = vec![0; SAMPLE_RATE as usize * 2];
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
            }
        }
        (
            words.join(" "),
            completed.expect("an utterance was completed"),
        )
    };
    tokio::join!(send, receive).1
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
    let file = long_recording(&pcm);
    let mut segments = Vec::new();
    let file_request = stt.transcribe_recording(file, |segment| {
        segments.push(segment);
        Ok(())
    });
    let (first, second, recording) = tokio::time::timeout(Duration::from_secs(120), async {
        tokio::join!(speak(left, &pcm), speak(right, &pcm), file_request)
    })
    .await
    .unwrap();
    let summary = recording.unwrap();
    let expected = "ask not what your country can do for you ask what you can do for your country";
    for (text, end_sample) in [first, second] {
        assert_eq!(normalized_words(&text), expected);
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
        [expected; 16].join(" ")
    );
    assert_eq!(summary.segments, segments.len() as u64);
    assert_eq!(stt.load().pending_samples, 0);
    assert_eq!(stt.load().live_sessions, 0);
    assert_eq!(stt.load().recordings, 0);
    let mut idle = stt.open_live(audio_format).unwrap();
    stt.shutdown();
    assert!(matches!(idle.output.next_event().await, Err(Error::Closed)));
}
