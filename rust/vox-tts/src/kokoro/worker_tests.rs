use super::*;

#[test]
fn a_piece_that_cannot_be_rendered_is_rejected_and_the_worker_keeps_serving() {
    let requests = concat!(
        r#"{"speaker":0,"speed":1.0,"phonemes":"silent"}"#,
        "\n",
        r#"{"speaker":0,"speed":1.0,"phonemes":"spoken"}"#,
        "\n",
    );
    let mut output = Vec::new();

    serve(&mut requests.as_bytes(), &mut output, |piece| {
        if piece.phonemes == "silent" {
            Err(Error::Rejected(
                "Kokoro returned silent or invalid audio".into(),
            ))
        } else {
            Ok(vec![0.25, -0.25])
        }
    })
    .unwrap();

    let mut expected =
        br#"{"status":"rejected","reason":"Kokoro returned silent or invalid audio"}"#.to_vec();
    expected.extend(b"\n{\"status\":\"output\",\"output\":2}\n");
    expected.extend(
        [0.25f32, -0.25]
            .iter()
            .flat_map(|sample| sample.to_le_bytes()),
    );
    assert_eq!(output, expected);
}

#[test]
fn a_piece_without_audio_is_rejected_and_the_worker_keeps_serving() {
    let requests = concat!(
        r#"{"speaker":0,"speed":1.0,"phonemes":"empty"}"#,
        "\n",
        r#"{"speaker":0,"speed":1.0,"phonemes":"spoken"}"#,
        "\n",
    );
    let mut output = Vec::new();
    serve(&mut requests.as_bytes(), &mut output, |piece| {
        if piece.phonemes == "empty" {
            rendered_samples(None)
        } else {
            rendered_samples(Some((SAMPLE_RATE as i32, &[0.25, -0.25])))
        }
    })
    .unwrap();
    let mut expected = br#"{"status":"rejected","reason":"Kokoro returned no audio"}"#.to_vec();
    expected.extend(b"\n{\"status\":\"output\",\"output\":2}\n");
    expected.extend(
        [0.25f32, -0.25]
            .iter()
            .flat_map(|sample| sample.to_le_bytes()),
    );
    assert_eq!(output, expected);
}

#[test]
fn an_engine_failure_ends_the_worker() {
    let requests = concat!(r#"{"speaker":0,"speed":1.0,"phonemes":"spoken"}"#, "\n");
    let mut output = Vec::new();
    let result = serve(&mut requests.as_bytes(), &mut output, |_| {
        Err(Error::Model("Kokoro could not run the model".into()))
    });
    assert!(matches!(result, Err(Error::Model(_))));
    assert!(output.is_empty());
}

#[test]
fn a_malformed_request_line_ends_the_worker() {
    let mut output = Vec::new();
    let result = serve(&mut "no newline".as_bytes(), &mut output, |_| {
        Ok(vec![0.25])
    });
    assert!(matches!(result, Err(Error::Invalid(_))));
    assert!(output.is_empty());
}
