//! Concurrent live transcription and synthesis load on the shared engines.

use crate::transcript_text::normalize;
use std::time::Duration;
use tokio::time::{sleep_until, Instant};
use vox::Vox;
use vox_stt::{LiveEvent, LiveSession, SAMPLE_RATE};
use vox_tts::{Event, Request, Usage, Voice};

pub(crate) async fn speak(live: LiveSession, pcm: &[i16]) -> (String, Duration) {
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

pub(crate) async fn synthesize(vox: &Vox, usage: Usage, text: String) -> Duration {
    let start = Instant::now();
    let mut stream = vox
        .kokoro()
        .synthesize_text(
            Request {
                usage,
                voice: Voice::Default,
                speed: 1.0,
                language: None,
                generation: Default::default(),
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
            Event::SpanStarted { .. } | Event::SpanSized { .. } => (),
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
