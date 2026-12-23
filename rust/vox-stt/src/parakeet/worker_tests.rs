use super::*;
use crate::parakeet::engine::serving_warmup_window;

fn window(samples: &[f32]) -> Vec<u8> {
    let mut bytes = (samples.len() as u32).to_le_bytes().to_vec();
    bytes.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
    bytes
}

#[test]
fn a_window_that_cannot_be_transcribed_is_rejected_and_the_worker_keeps_serving() {
    let mut requests = window(&[f32::NAN]);
    requests.extend(window(&[0.25]));
    let mut output = Vec::new();

    serve(&mut requests.as_slice(), &mut output, |audio| {
        if audio[0].is_nan() {
            Err(Error::InvalidAudio("non-finite sample sent to Parakeet"))
        } else {
            Ok(Recognition {
                text: "hello".into(),
                tokens: vec!["hello".into()],
                offsets: vec![0],
                durations: Vec::new(),
            })
        }
    })
    .unwrap();

    let output = String::from_utf8(output).unwrap();
    let mut replies = output.lines();
    assert_eq!(
        replies.next(),
        Some(r#"{"status":"rejected","reason":"non-finite sample sent to Parakeet"}"#)
    );
    assert_eq!(
        replies.next(),
        Some(r#"{"status":"output","output":{"text":"hello","tokens":["hello"],"offsets":[0]}}"#)
    );
    assert_eq!(replies.next(), None);
}

#[test]
fn an_engine_failure_ends_the_worker() {
    let mut output = Vec::new();
    let result = serve(&mut window(&[0.25]).as_slice(), &mut output, |_| {
        Err(Error::Model("Parakeet returned no result".into()))
    });
    assert!(matches!(result, Err(Error::Model(_))));
    assert!(output.is_empty());
}

#[test]
fn an_invalid_window_size_ends_the_worker() {
    let mut output = Vec::new();
    let result = serve(&mut window(&[]).as_slice(), &mut output, |_| {
        unreachable!("an empty window is never transcribed")
    });
    assert!(matches!(result, Err(Error::InvalidAudio(_))));
    assert!(output.is_empty());
}

#[test]
fn serving_checks_the_largest_supported_decode_without_altering_speech() {
    let speech = &[0.25, -0.5, 0.125];
    let window = serving_warmup_window(speech).unwrap();
    assert_eq!(window.len(), MAX_WINDOW_SAMPLES);
    assert_eq!(&window[..speech.len()], speech);
    assert!(window[speech.len()..].iter().all(|&sample| sample == 0.0));
}

#[test]
fn invalid_warmup_cannot_mark_the_worker_ready() {
    assert!(serving_warmup_window(&[]).is_err());
    assert!(serving_warmup_window(&vec![0.1; MAX_WINDOW_SAMPLES + 1]).is_err());
}
