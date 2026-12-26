//! Pond control socket for a realtime session.

use tokio::process::Command;

use crate::isis;

/// Drives the RTC channel of `session_id` and a PCM conversation channel,
/// each with a fresh assertion as forwarded by the ISIS gateway.
pub(crate) async fn verify_pond_control(base_url: &str, session_id: &str) {
    let output = Command::new("python3").args(["-B", "-c", r#"
import json
import sys
from websockets.sync.client import connect

base, session_id, assertions = sys.argv[1:]
first, second = json.loads(assertions)
url = base.replace('http://', 'ws://', 1) + '/v1/socket'
topic = f'/rtc/{session_id}'
with connect(url, subprotocols=['vox.v1'], additional_headers={'x-isis-assertion': first}, open_timeout=10) as socket:
    assert socket.subprotocol == 'vox.v1'
    def request(action, event, payload, request_id):
        socket.send(json.dumps({
            'action': action, 'event': event, 'payload': payload,
            'requestId': request_id, 'channelName': topic,
        }))

    def receive(expected, predicate=lambda message: True):
        for _ in range(12):
            message = json.loads(socket.recv(timeout=5))
            event = message.get('event')
            assert event not in ('error', 'rtc.signaling_error'), message
            if event == expected and predicate(message):
                return message.get('payload') or {}
        raise AssertionError(f'Did not receive {expected}')

    receive('CONNECTION')
    request('JOIN_CHANNEL', 'join', {}, 'join')
    receive('ACKNOWLEDGE', lambda message: message.get('channelName') == topic)
    request('BROADCAST', 'session.update', {
        'session': {
            'stt_model': 'parakeet', 'input_audio_transcription.model': 'wrong-stt',
            'tts_model': 'kokoro', 'output_audio_generation': {'model': 'wrong-tts'},
            'voice': None, 'language': None, 'sample_rate': None,
            'turn_profile': 'browser_default', 'profile': 'ignored',
            'turn_detector': 'livekit', 'eou_model': 'ignored',
            'vad_backend': 'silero', 'vad': 'ignored',
            'turn_policy': {'allow_interrupt_while_speaking': False},
            'policy': {'vad_min_silence_ms': 800},
        },
    }, 'configure')
    session = receive('session.created')['session']
    assert session['stt_model'] == 'parakeet-stt:tdt-0.6b-v3', session
    assert session['tts_model'] == 'kokoro-tts:v1.0' and session['voice'] == 'af_heart', session
    assert session['turn_profile'] == 'browser_default' and session['turn_detector'] == 'smart-turn', session
    assert session['turn_policy']['allow_interrupt_while_speaking'] is False, session
    assert session['sample_rate'] == session['output_sample_rate'] == 48000, session
    assert session['output_audio_format'] == 'pcm16', session
    request('BROADCAST', 'rtc.close', {'reason': 'session_alias_fixture_done'}, 'close')
    assert receive('rtc.session.closed')['reason'] == 'session_alias_fixture_done'

topic = '/conversation/reply-alias-fixture'
with connect(url, subprotocols=['vox.v1'], additional_headers={'x-isis-assertion': second}, open_timeout=10) as socket:
    assert socket.subprotocol == 'vox.v1'
    receive('CONNECTION')
    request('JOIN_CHANNEL', 'join', {}, 'join')
    receive('ACKNOWLEDGE', lambda message: message.get('channelName') == topic)
    request('BROADCAST', 'session.update', {'stt_model': 'parakeet', 'tts_model': 'kokoro'}, 'configure')
    receive('session.created')

    request('BROADCAST', 'response.start', {
        'generation_id': 'ignored-root',
        'response': {'generation_id': ' first ', 'generationId': 'ignored-alias'},
    }, 'first')
    first = receive('response.created')
    assert first['generation_id'] == 'first', first
    assert first['output'] == {
        'model': 'kokoro-tts:v1.0', 'voice': 'af_heart', 'language': 'en', 'speed': 1.0, 'params': {},
    }, first

    request('BROADCAST', 'response.start', {
        'supersedes_generation_id': 'first',
        'response': {'generationId': 'second', 'supersedes_generation_id': 'ignored-nested'},
    }, 'second')
    cancelled = receive('response.cancelled')
    assert cancelled['response_id'] == first['response_id'] and cancelled['reason'] == 'superseded', cancelled
    assert cancelled['superseded_by_generation_id'] == 'second', cancelled
    second = receive('response.created')
    assert second['generation_id'] == 'second' and second['supersedes_generation_id'] == 'first', second

    request('BROADCAST', 'response.delta', {
        'generation_id': 'second', 'delta': '',
        'response': {'generation_id': None, 'text': 'This is the replacement.'},
    }, 'delta')
    request('BROADCAST', 'response.commit', {
        'generation_id': 'second', 'response': {'generation_id': None},
    }, 'commit')
    committed = receive('response.committed')
    assert committed['response_id'] == second['response_id'] and committed['generation_id'] == 'second', committed
    audio = receive('response.audio.delta')
    assert audio['response_id'] == second['response_id'] and audio['audio'], audio.keys()
"#, base_url, session_id, &isis::assertions([("GET", "/v1/socket"); 2])]).kill_on_drop(true).output().await.unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
