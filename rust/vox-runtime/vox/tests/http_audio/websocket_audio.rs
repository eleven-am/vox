//! Narration, recording and realtime transcription over websockets.

use crate::{isis, EXPECTED};
use tokio::process::Command;

pub(crate) async fn verify_narration_socket(base_url: &str) {
    let output = Command::new("python3").args(["-B", "-c", r#"
import json
import subprocess
import sys
import time
from contextlib import ExitStack
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosedOK, InvalidStatus

url = sys.argv[1].replace("http://", "ws://", 1) + "/v1/audio/speech/stream"
try:
    with connect(url, open_timeout=10):
        raise AssertionError("Unauthenticated WebSocket was accepted")
except InvalidStatus as error:
    assert error.response.status_code == 401, error.response.status_code

assertions = iter(json.loads(sys.argv[2]))
def headers():
    return {"x-isis-assertion": next(assertions)}
for model, message in (("kokoro:v2", "Model is not installed"), ("parakeet", "Requested model is not a TTS model")):
    with connect(url, additional_headers=headers(), open_timeout=10) as socket:
        socket.send(json.dumps({"type":"config", "model":model}))
        assert json.loads(socket.recv(timeout=10)) == {"type":"error", "message":message}
config = '{"type":"config","voice":"af_heart"}'
with ExitStack() as active:
    sessions = []
    for _ in range(4):
        socket = active.enter_context(connect(url, additional_headers=headers(), open_timeout=10))
        socket.send(config)
        assert json.loads(socket.recv(timeout=10))["type"] == "ready"
        sessions.append(socket)
    with connect(url, additional_headers=headers(), open_timeout=10) as socket:
        socket.send(config)
        assert json.loads(socket.recv(timeout=10))["type"] == "error"
    sessions[0].close()
    deadline = time.monotonic() + 5
    while True:
        with connect(url, additional_headers=headers(), open_timeout=10) as socket:
            socket.send(config)
            event = json.loads(socket.recv(timeout=10))
            if event["type"] == "ready":
                break
            assert event["type"] == "error" and time.monotonic() < deadline, event
        time.sleep(0.05)

for codec in ("pcm16", "opus", "mp3"):
    with connect(url, additional_headers=headers(), open_timeout=10) as socket:
        socket.send(json.dumps({"type":"config", "voice":"af_heart", "chunk_chars":28, "response_format":codec}))
        ready = json.loads(socket.recv(timeout=10))
        assert ready == {"type":"ready", "model":"kokoro-tts:v1.0", "voice":"af_heart", "chunk_chars":28, "response_format":codec}, ready
        socket.send(b"not text")
        assert json.loads(socket.recv(timeout=10))["type"] == "error"
        socket.send('{"type":"unknown_dialog_command"}')
        error = json.loads(socket.recv(timeout=10))
        assert error["type"] == "error" and "unknown_dialog_command" in error["message"], error
        socket.send(json.dumps({"type":"text", "text":"Rain has stopped. "}))
        socket.send(json.dumps({"type":"text", "text":"Would you like some coffee?"}))
        socket.send('{"type":"end"}')
        start = json.loads(socket.recv(timeout=30))
        assert start == {"type":"audio_start", "sample_rate":24000, "response_format":codec}, start
        packets, progress = [], []
        while True:
            message = socket.recv(timeout=30)
            if isinstance(message, bytes):
                assert message
                packets.append(message)
                continue
            event = json.loads(message)
            if event["type"] == "progress":
                progress.append(event)
                continue
            assert event["type"] == "done" and event["response_format"] == codec, event
            assert event["audio_duration_ms"] > 0 and event["text_length"] == 44, event
            break
        assert len(progress) == 2 and packets, progress
        assert [p["chunks_completed"] for p in progress] == [1, 2], progress
        assert all(p["chunks_total"] == 2 and p["total_chars"] == 44 for p in progress), progress
        assert [p["completed_chars"] for p in progress] == [17, 44], progress
        audio = b"".join(packets)
        if codec == "pcm16":
            assert len(audio) % 2 == 0 and any(audio)
            assert len(audio) // 48 == event["audio_duration_ms"]
        elif codec == "opus":
            assert all(len(packet) <= 1275 and not packet.startswith(b"OggS") for packet in packets)
            assert 0 <= len(packets) * 20 - event["audio_duration_ms"] <= 20
        else:
            assert audio[0] == 0xff and audio[1] & 0xe0 == 0xe0, audio[:8]
        try:
            raise AssertionError(f'Unexpected message after done: {socket.recv(timeout=10)}')
        except ConnectionClosedOK as closed:
            assert closed.rcvd is not None and closed.rcvd.code == 1000, closed
            decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "pipe:1"], input=audio, capture_output=True, check=True)
            assert len(decoded.stdout) >= event["audio_duration_ms"] * 48
"#, base_url, &isis::assertions([("GET", "/v1/audio/speech/stream"); 128])]).kill_on_drop(true).output().await.unwrap();
    assert!(
        output.status.success(),
        "Speech WebSocket failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

pub(crate) async fn verify_recording_socket(base_url: &str, fixture: &std::path::Path) {
    let output = Command::new("python3").args(["-B", "-c", r#"
import io
import json
import re
import subprocess
import sys
import wave
from contextlib import ExitStack
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosedOK, InvalidStatus

base, key, fixture, expected = sys.argv[1:]
url = base.replace('http://', 'ws://', 1) + '/v1/audio/transcriptions/stream'
try:
    with connect(url, open_timeout=10):
        raise AssertionError('Unauthenticated transcription stream was accepted')
except InvalidStatus as error:
    assert error.response.status_code == 401, error.response.status_code

assertions = iter(json.loads(key))
def headers():
    return {'x-isis-assertion': next(assertions)}
for model, message in (('parakeet:unknown', 'Model is not installed'), ('kokoro', 'Requested model is not an STT model')):
    with connect(url, additional_headers=headers(), open_timeout=10) as socket:
        socket.send(json.dumps({'type':'config', 'model':model}))
        assert json.loads(socket.recv(timeout=10)) == {'type':'error', 'message':message}
with ExitStack() as active:
    sessions = []
    for _ in range(2):
        socket = active.enter_context(connect(url, additional_headers=headers(), open_timeout=10))
        socket.send('{"type":"config"}')
        assert json.loads(socket.recv(timeout=10))['type'] == 'ready'
        sessions.append(socket)
    with connect(url, additional_headers=headers(), open_timeout=10) as socket:
        socket.send('{"type":"config"}')
        assert json.loads(socket.recv(timeout=10)) == {'type':'error', 'message':'Speech capacity is full'}
    for socket in sessions:
        socket.close()

pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', fixture, '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'])
chunk_ms = (len(pcm) + 31) // 32
assert 1000 <= chunk_ms <= 15000
pcm = pcm.ljust(chunk_ms * 32, b'\x00')

def wav(pcm):
    data = io.BytesIO()
    with wave.open(data, 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(pcm)
    return data.getvalue()

for codec in ('pcm16', 'wav'):
    with connect(url, additional_headers=headers(), open_timeout=10) as socket:
        socket.send(json.dumps({'type':'config', 'input_format':codec, 'language':'en', 'chunk_ms':chunk_ms, 'overlap_ms':500, 'word_timestamps':True}))
        ready = json.loads(socket.recv(timeout=10))
        assert ready == {'type':'ready', 'model':'parakeet-stt:tdt-0.6b-v3', 'input_format':codec, 'sample_rate':16000, 'chunk_ms':chunk_ms, 'overlap_ms':500}, ready
        for frame in (pcm[:3200], pcm[3200:]):
            socket.send(frame if codec == 'pcm16' else wav(frame))
        socket.send('{"type":"end"}')
        progress = json.loads(socket.recv(timeout=30))
        assert progress == {'type':'progress', 'uploaded_ms':chunk_ms, 'processed_ms':chunk_ms - 500, 'chunks_completed':1}, progress
        while True:
            done = json.loads(socket.recv(timeout=30))
            if done['type'] != 'progress':
                break
        assert done['type'] == 'done' and done['language'] == 'en', done
        assert done['duration_ms'] == chunk_ms, done
        assert ' '.join(re.findall(r'[a-z0-9]+', done['text'].lower())) == expected, done
        words = [word for segment in done['segments'] for word in segment['words']]
        assert len(words) >= 10, done
        assert all(0 <= word['start_ms'] <= word['end_ms'] <= done['duration_ms'] for word in words), words
        assert all(left['end_ms'] <= right['start_ms'] for left, right in zip(words, words[1:])), words
        try:
            raise AssertionError(f'Unexpected message after done: {socket.recv(timeout=10)}')
        except ConnectionClosedOK as closed:
            assert closed.rcvd is not None and closed.rcvd.code == 1000, closed

with connect(url, additional_headers=headers(), open_timeout=10) as socket:
    socket.send('{"type":"config","input_format":"wav"}')
    assert json.loads(socket.recv(timeout=10))['type'] == 'ready'
    socket.send(b'not a WAV container')
    assert json.loads(socket.recv(timeout=10))['type'] == 'error'
    try:
        raise AssertionError(f'Unexpected message after decode failure: {socket.recv(timeout=10)}')
    except ConnectionClosedOK as closed:
        assert closed.rcvd is not None and closed.rcvd.code == 1000, closed

with connect(url, additional_headers=headers(), open_timeout=10) as socket:
    socket.send('{"type":"config"}')
    assert json.loads(socket.recv(timeout=10))['type'] == 'ready'
    socket.send(b'\x00')
    error = json.loads(socket.recv(timeout=10))
    assert error['type'] == 'error' and 'complete PCM16 samples' in error['message'], error
    try:
        raise AssertionError(f'Unexpected message after incomplete PCM: {socket.recv(timeout=10)}')
    except ConnectionClosedOK as closed:
        assert closed.rcvd is not None and closed.rcvd.code == 1000, closed
"#, base_url, &isis::assertions([("GET", "/v1/audio/transcriptions/stream"); 8]), fixture.to_str().unwrap(), EXPECTED]).kill_on_drop(true).output().await.unwrap();
    assert!(
        output.status.success(),
        "Recording WebSocket failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

pub(crate) async fn verify_realtime_socket(
    base_url: &str,
    fixture: &std::path::Path,
    with_context: bool,
) {
    let output = Command::new("python3").args(["-B", "-c", r#"
import json
import re
import subprocess
import sys
import time
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosedOK

base, key, fixture, expected, with_context = sys.argv[1:]
url = base.replace('http://', 'ws://', 1) + '/v1/audio/stream'
assertions = iter(json.loads(key))
def headers():
    return {'x-isis-assertion': next(assertions)}
for model, message in (('parakeet:unknown', 'Model is not installed'), ('kokoro', 'Requested model is not an STT model')):
    with connect(url, additional_headers=headers(), open_timeout=10) as socket:
        socket.send(json.dumps({'type':'config', 'model':model}))
        assert json.loads(socket.recv(timeout=10)) == {'type':'error', 'message':message}
pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', fixture, '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'])
with connect(url, additional_headers=headers(), open_timeout=10) as socket:
    socket.send('{"type":"config","include_word_timestamps":true,"temperature":0.3,"speech_context":true,"partials":true,"partial_window_ms":750,"partial_stride_ms":500}')
    assert json.loads(socket.recv(timeout=10)) == {'type':'ready'}
    socket.send(b'\x00')
    error = json.loads(socket.recv(timeout=10))
    assert error['type'] == 'error' and 'complete PCM16' in error['message'], error
    two_utterances = pcm + bytes(16000 * 2 * 2) + pcm
    for offset in range(0, len(two_utterances), 640):
        socket.send(two_utterances[offset:offset+640])
        time.sleep(0.02)
    socket.send('{"type":"end"}')
    final = []
    partial = []
    while True:
        event = json.loads(socket.recv(timeout=30))
        if event['type'] == 'done':
            break
        assert event['type'] in ('speech_started', 'speech_stopped', 'transcript'), event
        if event['type'] == 'transcript':
            (partial if event['is_partial'] else final).append(event)
    assert partial and len(final) == 2, (partial, final)
    assert all(
        'speech_context' not in result and result['end_ms'] > result['start_ms'] >= 0
        and all(0 <= word['start_ms'] <= word['end_ms'] <= result['end_ms'] for word in result['words'])
        for result in partial if result.get('words')
    ), partial
    assert any(result.get('words') for result in partial), partial
    assert final[1]['start_ms'] >= final[0]['end_ms'], final
    for result in final:
        assert result['speech_context']['schema_version'] == 2, result
        if with_context == 'off':
            assert result['speech_context']['status'] == 'failed', result
        assert ' '.join(re.findall(r'[a-z0-9]+', result['text'].lower())) == expected, result
        assert result['segments'][0]['start_ms'] == 0, result
        assert result['segments'][0]['language'] == 'en' and result['segments'][0]['confidence'] is None, result
        assert result['words'] == [word for segment in result['segments'] for word in segment['words']], result
        assert result['words'] and all(0 <= word['start_ms'] <= word['end_ms'] <= result['audio_duration_ms'] for word in result['words'])
    try:
        raise AssertionError(f'Unexpected message after done: {socket.recv(timeout=10)}')
    except ConnectionClosedOK as closed:
        assert closed.rcvd is not None and closed.rcvd.code == 1000, closed
"#, base_url, &isis::assertions([("GET", "/v1/audio/stream"); 4]), fixture.to_str().unwrap(), EXPECTED, if with_context { "on" } else { "off" }]).kill_on_drop(true).output().await.unwrap();
    assert!(
        output.status.success(),
        "Realtime WebSocket failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
