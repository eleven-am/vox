//! External clients run as processes: curl and the OpenAI Python SDK.

use crate::isis;
use std::process::Stdio;
use tokio::process::Command;

pub(crate) async fn curl<'a>(arguments: impl IntoIterator<Item = &'a str>) -> Vec<u8> {
    let output = Command::new("curl")
        .args(["--fail-with-body", "-sS", "--max-time", "180"])
        .args(arguments)
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "curl failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

pub(crate) async fn sdk_transcribe(base_url: &str, recording: &std::path::Path) -> Vec<u8> {
    let sdk_url = format!("{base_url}/v1");
    let output = Command::new("python3")
        .args([
            "-B",
            "-c",
            r#"
import sys
from openai import OpenAI

import json
assertions = iter(json.loads(sys.argv[2]))
client = OpenAI(base_url=sys.argv[1], api_key="isis", timeout=180, max_retries=0)
def headers():
    return {"x-isis-assertion": next(assertions)}
with open(sys.argv[3], "rb") as audio:
    result = client.audio.transcriptions.create(file=audio, model="parakeet-stt:tdt-0.6b-v3", extra_headers=headers())
with open(sys.argv[3], "rb") as audio:
    verbose = client.audio.transcriptions.create(
        file=audio, model="parakeet-stt:tdt-0.6b-v3", language="en", extra_headers=headers(),
        response_format="verbose_json", timestamp_granularities=["word", "segment"], temperature=0.3,
    )
assert verbose.text == result.text and verbose.language == "en"
assert verbose.segments and verbose.words
assert all(0 <= word.start <= word.end <= verbose.duration for word in verbose.words)
assert any(word.end > word.start for word in verbose.words)
assert all(left.end <= right.start for left, right in zip(verbose.words, verbose.words[1:]))
assert " ".join(word.word for word in verbose.words) == verbose.text
with open(sys.argv[3], "rb") as audio:
    response = client.audio.transcriptions.with_raw_response.create(
        file=audio, model="parakeet-stt:tdt-0.6b-v3", language="en", extra_headers=headers(),
        response_format="vtt",
    )
assert response.headers["content-type"] == "text/vtt; charset=utf-8"
vtt = response.http_response.text
assert vtt.startswith("WEBVTT\n\n") and vtt.endswith("\n\n")
def milliseconds(stamp):
    hours, minutes, seconds = stamp.split(":")
    return (int(hours)*3600 + int(minutes)*60)*1000 + round(float(seconds)*1000)
position = 0
for cue in vtt[8:-2].split("\n\n"):
    timing, *lines = cue.splitlines()
    start, end = map(milliseconds, timing.split(" --> "))
    assert 1 <= len(lines) <= 2, cue
    words = " ".join(lines).split()
    expected = verbose.words[position:position + len(words)]
    assert words == [w.word for w in expected], cue
    assert abs(start - round(expected[0].start * 1000)) <= 1, cue
    assert abs(end - round(expected[-1].end * 1000)) <= 1, cue
    position += len(words)
assert position == len(verbose.words), vtt
extras = verbose.model_extra or {}
assert extras["entities"] == [] and extras["topics"] == [], extras
print(result.model_dump_json(exclude_unset=True))
"#,
            &sdk_url,
            &isis::assertions([("POST", "/v1/audio/transcriptions"); 3]),
        ])
        .arg(recording)
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "OpenAI SDK failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}
