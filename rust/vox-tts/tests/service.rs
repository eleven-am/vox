use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tokio::time::{sleep, timeout, Duration};
use vox_runtime::{Class, Engine, Gpu};
use vox_tts::{
    Capabilities, Error, Event, Pcm, Request, Result, Synthesizer, Tts, Usage, Voice, VoiceInfo,
};

struct TestVoice {
    calls: Arc<AtomicUsize>,
    fail: bool,
}

impl Synthesizer for TestVoice {
    type Prepared = String;

    fn capabilities(&self) -> Capabilities {
        static VOICES: &[VoiceInfo] = &[VoiceInfo {
            id: "default",
            language: "en",
            gender: None,
        }];
        Capabilities {
            model: "test",
            sample_rate: 24_000,
            default_voice: Some("default"),
            presets: VOICES,
            reference_voice: false,
        }
    }

    fn validate(&self, _: &Request) -> Result<()> {
        Ok(())
    }

    async fn prepare(&self, text: String, _: Arc<Request>) -> Result<Vec<String>> {
        Ok(vec![text])
    }

    async fn synthesize(&self, piece: String) -> Result<Pcm> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail {
            return Err(Error::Model("worker exited".into()));
        }
        let value = if piece.starts_with("Second") {
            0.2
        } else {
            0.1
        };
        Ok(Pcm {
            samples: vec![value; 12_288],
            sample_rate: 24_000,
        })
    }
}

fn request() -> Request {
    Request {
        usage: Usage::Reply,
        voice: Voice::Default,
        speed: 1.0,
        language: None,
        generation: Default::default(),
    }
}

async fn next_audio(output: &mut vox_tts::Synthesis) -> Option<Event> {
    loop {
        let event = output.next_event().await.unwrap();
        if !matches!(
            event,
            Some(Event::SpanStarted { .. } | Event::SpanSized { .. })
        ) {
            return event;
        }
    }
}

#[tokio::test]
async fn opening_audio_arrives_before_finish_then_all_blocks_are_ordered() {
    let tts = Tts::new(
        Gpu::start().unwrap(),
        TestVoice {
            calls: Arc::default(),
            fail: false,
        },
    )
    .unwrap();
    let (mut text, mut output) = tts.open(request()).unwrap();
    text.send("First sentence. Second").await.unwrap();
    let first = timeout(Duration::from_secs(3), next_audio(&mut output))
        .await
        .unwrap();
    assert!(matches!(first, Some(Event::Audio(audio)) if audio.samples == vec![0.1; 2048]));
    text.send(" sentence.").await.unwrap();
    text.finish().await.unwrap();
    for expected in [0.1; 5].into_iter().chain([0.2; 6]) {
        let next = next_audio(&mut output).await;
        assert!(matches!(next, Some(Event::Audio(audio)) if audio.samples == vec![expected; 2048]));
    }
    assert!(matches!(
        next_audio(&mut output).await,
        Some(Event::Completed { samples: 24_576 })
    ));
    assert!(output.next_event().await.unwrap().is_none());
}

#[tokio::test]
async fn reply_spans_carry_source_text_and_exact_pcm_boundaries() {
    let tts = Tts::new(
        Gpu::start().unwrap(),
        TestVoice {
            calls: Arc::default(),
            fail: false,
        },
    )
    .unwrap();
    let mut stream = tts
        .synthesize_text(request(), "First sentence. Second sentence.".into())
        .unwrap();
    let mut samples = 0;
    for (source, end) in [("First sentence. ", 12_288), ("Second sentence.", 24_576)] {
        assert!(matches!(
            stream.next_event().await.unwrap(),
            Some(Event::SpanStarted { text }) if text == source
        ));
        assert!(matches!(
            stream.next_event().await.unwrap(),
            Some(Event::SpanSized { through_sample }) if through_sample == end
        ));
        while samples < end {
            let Some(Event::Audio(audio)) = stream.next_event().await.unwrap() else {
                panic!("missing span audio");
            };
            samples += audio.samples.len() as u64;
        }
        assert_eq!(samples, end);
    }
    assert!(matches!(
        stream.next_event().await.unwrap(),
        Some(Event::Completed { samples: 24_576 })
    ));
}

#[tokio::test]
async fn opening_clause_starts_audio_before_the_reply_is_committed() {
    let tts = Tts::new(
        Gpu::start().unwrap(),
        TestVoice {
            calls: Arc::default(),
            fail: false,
        },
    )
    .unwrap();
    let (mut text, mut output) = tts.open(request()).unwrap();
    text.send("Before I send the report to everyone who worked on the project, ")
        .await
        .unwrap();
    let first = timeout(Duration::from_secs(3), next_audio(&mut output))
        .await
        .expect("a complete opening clause did not start audio before commit");
    assert!(matches!(first, Some(Event::Audio(audio)) if !audio.samples.is_empty()));
    text.send("I will check the numbers once more.")
        .await
        .unwrap();
    text.finish().await.unwrap();
    timeout(Duration::from_secs(3), async {
        while let Some(event) = output.next_event().await.unwrap() {
            if matches!(event, Event::Completed { samples: 24_576 }) {
                return;
            }
        }
        panic!("the reply did not complete with both clauses");
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn an_explicit_sentence_boundary_starts_audio_without_another_text_packet() {
    let tts = Tts::new(
        Gpu::start().unwrap(),
        TestVoice {
            calls: Arc::default(),
            fail: false,
        },
    )
    .unwrap();
    let (mut text, mut output) = tts.open(request()).unwrap();
    text.send("First sentence.").await.unwrap();
    text.flush_boundary().await.unwrap();
    let first = timeout(Duration::from_secs(3), next_audio(&mut output))
        .await
        .unwrap();
    assert!(matches!(first, Some(Event::Audio(audio)) if !audio.samples.is_empty()));
}

#[tokio::test]
async fn slow_reader_does_not_hold_gpu_and_drop_discards_remaining_text() {
    let gpu = Gpu::start().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let tts = Tts::new(
        gpu.clone(),
        TestVoice {
            calls: Arc::clone(&calls),
            fail: false,
        },
    )
    .unwrap();
    let output = tts
        .synthesize_text(request(), "First sentence. Second sentence.".into())
        .unwrap();
    timeout(Duration::from_secs(3), async {
        while calls.load(Ordering::SeqCst) != 1 {
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    let decode = timeout(
        Duration::from_secs(3),
        gpu.run(Engine::Recognition, Class::LiveFinal, 1, async { "final" }),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(decode, "final");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    drop(output);
    timeout(Duration::from_secs(3), async {
        while tts.load().replies != 0 {
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn preset_errors_and_worker_failure_do_not_fabricate_audio() {
    let gpu = Gpu::start().unwrap();
    let tts = Tts::new(
        gpu.clone(),
        TestVoice {
            calls: Arc::default(),
            fail: true,
        },
    )
    .unwrap();
    let mut invalid = request();
    invalid.voice = Voice::Preset("missing".into());
    assert!(matches!(tts.open(invalid), Err(Error::Unsupported(_))));
    let mut output = tts.synthesize_text(request(), "Hello.".into()).unwrap();
    assert!(matches!(
        output.next_event().await,
        Ok(Some(Event::SpanStarted { .. }))
    ));
    assert!(
        matches!(output.next_event().await, Err(Error::Model(reason)) if reason == "worker exited")
    );
    timeout(Duration::from_secs(3), async {
        while tts.load().gpu.available {
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    assert!(matches!(tts.open(request()), Err(Error::Closed)));
    assert!(gpu
        .run(Engine::Recognition, Class::LiveFinal, 1, async {})
        .await
        .is_ok());
}
