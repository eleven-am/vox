import http.client
import json
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import Mock, mock_open, patch

from contract import (
    RecordingFixture,
    Server,
    context_observation,
    differences,
    grpc_recording_observation,
    load_recording_fixture,
    load_reference,
    main,
    model_discovery,
    observe_grpc,
    observe_http,
    observe_recordings,
    preset_discovery,
    readable_recording_payload,
    recording_observation,
    request,
    verbose_recording_observation,
    wav_observation,
)


def complete_context():
    return {
        "schema_version": 2,
        "status": "complete",
        "emotions": [{"label": "neutral", "start_ms": 10, "end_ms": 70}],
        "vocal": [],
        "sounds": [{"label": "speech", "start_ms": 10, "end_ms": 70, "score": 0.9}],
    }


def aligned_grpc_recording(wire):
    response = wire.TranscribeResponse(
        model="parakeet-stt:tdt-0.6b-v3", text="Hello world.", language="en",
        duration_ms=700, processing_ms=5,
        segments=[wire.TranscriptSegment(text="Hello world.", start_ms=12, end_ms=690, words=[
            wire.WordTimestamp(word="Hello", start_ms=20, end_ms=209),
            wire.WordTimestamp(word="world.", start_ms=301, end_ms=520),
        ])],
    )
    response.speech_context.update(complete_context())
    return response


def verbose_recording():
    return {
        "model": "parakeet-stt:tdt-0.6b-v3",
        "language": "en",
        "duration": 0.7,
        "entities": [],
        "topics": [],
        "processing_ms": 5,
        "text": "D’accord, café.",
        "segments": [{"text": "D’accord, café.", "start": 0.01, "end": 0.69}],
        "words": [
            {"word": "D’accord", "start": 0.02, "end": 0.2},
            {"word": "café", "start": 0.3, "end": 0.52},
        ],
    }


class ContractTest(unittest.TestCase):
    def test_http_probe_checks_pcm_and_optional_chatterbox_synthesis(self):
        def encoded(content_type, filename, data):
            headers = Message()
            headers["Content-Type"] = content_type
            headers["Content-Disposition"] = f"attachment; filename={filename}"
            return 200, headers, data

        model_rows = [
            dict(name=name, type=kind, format="onnx", architecture=name, size_bytes=1, description="")
            for name, kind in (
                ("parakeet-stt:tdt-0.6b-v3", "stt"),
                ("kokoro-tts:v1.0", "tts"),
                ("chatterbox-tts-turbo:0.1.7", "tts"),
            )
        ]
        voice_rows = [{
            "id": "af_heart",
            "name": "Heart",
            "language": "en",
            "gender": None,
            "description": None,
            "is_cloned": False,
        }]
        pcm = struct.pack("<h", 64)
        wav = (
            b"RIFF" + b"\xff" * 4 + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, 24_000, 48_000, 2, 16)
            + b"data" + b"\xff" * 4 + pcm
        )
        with patch("contract.http.client.HTTPConnection"), patch("contract.request") as request:
            request.side_effect = [(200, {}, b'{"status":"ok"}')] * 4 + [
                (200, {}, json.dumps({"models": model_rows}).encode()),
                (200, {}, json.dumps({"voices": voice_rows}).encode()),
                encoded("audio/wav", "speech.wav", wav),
                encoded("audio/mpeg", "speech.mp3", b"\xff\xfb"),
                encoded("audio/L16", "speech.pcm", pcm),
                encoded("audio/wav", "speech.wav", wav),
            ]
            result = observe_http("vox.test", 11435, None, chatterbox=True)
        self.assertEqual(result["raw_speech"], {
            "content_type": "audio/l16", "attachment": "attachment; filename=speech.pcm",
        })
        self.assertEqual(result["chatterbox_speech"]["sample_rate"], 24_000)
        self.assertEqual(json.loads(request.call_args_list[-1].args[3]), {
            "input": "This is the Vox compatibility check.", "model": "chatterbox-tts-turbo:0.1.7",
        })

    def test_https_probe_sends_key_in_header_and_keeps_multipart_headers(self):
        response = Mock(status=200, headers=Mock())
        response.read.return_value = b""
        connection = Mock()
        connection.getresponse.return_value = response
        headers = {"Content-Type": "multipart/form-data; boundary=fixture"}

        request(connection, "POST", "/v1/audio/transcriptions", b"fixture", headers, api_key="synthetic-key")

        connection.request.assert_called_once_with(
            "POST", "/v1/audio/transcriptions", body=b"fixture",
            headers={**headers, "Authorization": "Bearer synthetic-key"},
        )
        self.assertNotIn("Authorization", headers)

    def test_api_key_requires_tls_before_opening_connections(self):
        with patch.dict("os.environ", {"VOX_CONTRACT_API_KEY": "synthetic-key"}), patch(
            "sys.argv", ["contract", "capture"]
        ), patch("sys.stderr"), patch("contract.observe_http") as observe:
            with self.assertRaises(SystemExit) as result:
                main()
            self.assertEqual(result.exception.code, 2)
            observe.assert_not_called()
        with self.assertRaisesRegex(ValueError, "requires TLS"):
            observe_http("vox.test", 11435, None, api_key="synthetic-key")
        with self.assertRaisesRegex(ValueError, "requires TLS"):
            observe_grpc("vox.test:9090", api_key="synthetic-key")

    def test_grpc_probe_uses_bearer_credentials_on_the_tls_channel(self):
        with patch("grpc.ssl_channel_credentials") as tls, patch("grpc.access_token_call_credentials") as token, patch(
            "grpc.composite_channel_credentials"
        ) as combine, patch("grpc.secure_channel", side_effect=ConnectionError) as channel:
            with self.assertRaises(ConnectionError):
                observe_grpc("vox.test:443", tls=True, api_key="synthetic-key")
            tls.assert_called_once_with()
            token.assert_called_once_with("synthetic-key")
            combine.assert_called_once_with(tls.return_value, token.return_value)
            channel.assert_called_once_with("vox.test:443", combine.return_value)

    def test_streamed_wav_preserves_its_observable_format(self):
        prefix = (
            b"RIFF" + b"\xff" * 4 + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
            + b"data" + b"\xff" * 4
        )
        self.assertEqual(wav_observation(prefix + b"\x80\x00"), {
            "encoding": 1,
            "channels": 1,
            "sample_rate": 24000,
            "bits": 16,
            "unknown_riff_size": True,
            "unknown_data_size": True,
        })
        with self.assertRaisesRegex(ValueError, "no audible samples"):
            wav_observation(prefix + b"\x00\x00")

    def test_comparison_does_not_ignore_missing_fields_or_changed_defaults(self):
        python = {"http": {"speech": {"rate": 24000, "format": "wav"}}}
        rust = {"http": {"speech": {"rate": 16000, "final": True}}}
        self.assertEqual(list(differences(python, rust)), [
            "http.speech.final", "http.speech.format", "http.speech.rate",
        ])

    def test_catalog_requires_both_observed_models(self):
        kokoro = dict(
            name="kokoro-tts:v1.0", type="tts", format="onnx",
            architecture="kokoro", size_bytes=12, description="Kokoro",
        )
        with self.assertRaisesRegex(ValueError, "parakeet-stt"):
            model_discovery([kokoro])

    def test_model_discovery_checks_types_without_requiring_identical_artifacts(self):
        rows = [
            dict(name="kokoro-tts:v1.0", type="tts", format="onnx",
                 architecture="kokoro", size_bytes=12, description="Kokoro"),
            dict(name="parakeet-stt:tdt-0.6b-v3", type="stt", format="pytorch",
                 architecture="parakeet", size_bytes=30, description="Parakeet"),
        ]
        self.assertEqual(model_discovery(rows), {
            "kokoro-tts:v1.0": "tts", "parakeet-stt:tdt-0.6b-v3": "stt",
        })
        for invalid in (
            rows + rows[:1],
            [{**rows[0], "type": "stt"}, rows[1]],
            [{**rows[0], "size_bytes": True}, rows[1]],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                model_discovery(invalid)

    def test_filtered_voice_contract_rejects_spurious_model_and_cloned_preset(self):
        voice = dict(id="af_heart", name="Heart", language="en-us", gender=None, description=None, is_cloned=False)
        self.assertEqual(preset_discovery([voice]), {"id": "af_heart", "is_cloned": False})
        self.assertEqual(
            preset_discovery([{**voice, "model": ""}], grpc=True),
            {"id": "af_heart", "is_cloned": False},
        )
        for row, grpc in (
            ({**voice, "is_cloned": True}, False),
            ({**voice, "model": None}, False),
            ({**voice, "model": "kokoro-tts:v1.0"}, True),
        ):
            with self.subTest(row=row, grpc=grpc), self.assertRaises(ValueError):
                preset_discovery([row], grpc=grpc)

    def test_recording_uses_readable_multipart_defaults_without_publishing_audio(self):
        fixture = Mock(name="fixture")
        fixture.name = "public.wav"
        fixture.open = mock_open(read_data=b"audio-content")
        filename, audio = load_recording_fixture(fixture)
        payload = readable_recording_payload(filename, audio, "fixture-boundary", False)
        self.assertIn(b'filename="public.wav"\r\n', payload)
        self.assertIn(b'name="speech_context"\r\n\r\nfalse', payload)
        self.assertIn(b'name="temperature"\r\n\r\n0', payload)
        self.assertTrue(payload.endswith(b"\r\n--fixture-boundary--\r\n"))

    def test_recording_checks_all_formats_against_one_reference_without_logging_payloads(self):
        fixture = RecordingFixture("public.wav", b"audio-content", ["d'accord", "café"])
        headers = Mock()
        headers.get_content_type.side_effect = ["application/json", "application/json", "text/plain", "application/json"]
        with patch("contract.request") as request:
            request.side_effect = [
                (200, headers, json.dumps({"text": "D’accord, café."}).encode()),
                (200, headers, json.dumps({"text": "D'accord café", "speech_context": complete_context()}).encode()),
                (200, headers, "D’accord, café.".encode()),
                (200, headers, json.dumps(verbose_recording()).encode()),
            ]
            result = observe_recordings(None, fixture)
        self.assertIn(b'name="speech_context"\r\n\r\nfalse', request.call_args_list[0].args[3])
        self.assertIn(b'name="speech_context"\r\n\r\ntrue', request.call_args_list[1].args[3])
        self.assertIn(b'name="response_format"\r\n\r\ntext', request.call_args_list[2].args[3])
        self.assertIn(b'name="response_format"\r\n\r\nverbose_json', request.call_args_list[3].args[3])
        self.assertIn(b'name="timestamp_granularities[]"\r\n\r\nsegment,word', request.call_args_list[3].args[3])
        self.assertTrue(result["plain"]["matches_reference"])
        self.assertEqual(result["with_context"]["context"]["status"], "complete")
        self.assertTrue(result["text"]["matches_reference"])
        self.assertTrue(result["verbose"]["word_timings"])
        report = json.dumps(result, ensure_ascii=False)
        for value in ("café", "neutral", "audio-content"):
            self.assertNotIn(value, report)

    def test_verbose_recording_requires_aligned_word_timings_and_omits_unsolicited_context(self):
        response = verbose_recording()
        reference = ["d'accord", "café"]
        response["words"][1]["end"] = 0.7
        with self.assertRaisesRegex(ValueError, "exceeds its segment"):
            verbose_recording_observation(response, reference)
        response["words"][1]["end"] = 0.52
        response["speech_context"] = None
        with self.assertRaisesRegex(ValueError, "Unexpected verbose recording JSON fields"):
            verbose_recording_observation(response, reference)

    def test_rust_verbose_requires_both_empty_annotation_arrays(self):
        for field in ("entities", "topics"):
            for value in (None, ["legacy"]):
                response = verbose_recording()
                if value is None:
                    del response[field]
                else:
                    response[field] = value
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "annotation"):
                    verbose_recording_observation(response, ["d'accord", "café"])

    def test_rust_grpc_requires_empty_annotations(self):
        from vox.grpc import vox_pb2 as wire

        for field in ("entities", "topics"):
            response = aligned_grpc_recording(wire)
            if field == "entities":
                response.entities.add()
            else:
                response.topics.append("legacy")
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "annotation"):
                grpc_recording_observation(response, ["hello", "world"])

    def test_python_legacy_annotations_are_not_in_the_http_report(self):
        response = verbose_recording()
        reference = ["d'accord", "café"]
        expected = verbose_recording_observation(response, reference)
        del response["topics"]
        response["entities"] = [{"text": "legacy"}]
        self.assertEqual(verbose_recording_observation(response, reference, server=Server.PYTHON), expected)

    def test_python_legacy_annotations_are_not_in_the_grpc_report(self):
        from vox.grpc import vox_pb2 as wire

        response = aligned_grpc_recording(wire)
        expected = grpc_recording_observation(response, ["hello", "world"])
        response.topics.append("legacy")
        self.assertEqual(grpc_recording_observation(response, ["hello", "world"], server=Server.PYTHON), expected)

    def test_nonempty_wrong_transcripts_do_not_pass(self):
        with self.assertRaisesRegex(ValueError, "normalized reference"):
            recording_observation({"text": "a different answer"}, ["the", "right", "answer"], speech_context=False)

    def test_grpc_recording_requires_real_aligned_words_and_complete_context(self):
        from vox.grpc import vox_pb2 as wire

        response = aligned_grpc_recording(wire)
        report = grpc_recording_observation(response, ["hello", "world"])
        self.assertTrue(report["word_timings"])
        self.assertEqual(report["context"]["status"], "complete")
        self.assertNotIn("Hello", json.dumps(report))
        self.assertNotIn("neutral", json.dumps(report))
        response.segments[0].words[1].end_ms = 701
        with self.assertRaisesRegex(ValueError, "word timing"):
            grpc_recording_observation(response, ["hello", "world"])
        response.segments[0].words[1].end_ms = 520
        response.segments[0].words[1].word = "squirrel"
        with self.assertRaisesRegex(ValueError, "word timings do not match"):
            grpc_recording_observation(response, ["hello", "world"])
        response.segments[0].words[1].word = "world."
        response.speech_context["sounds"][0]["end_ms"] = 701
        with self.assertRaisesRegex(ValueError, "exceeds recording duration"):
            grpc_recording_observation(response, ["hello", "world"])
        response.speech_context["sounds"][0]["end_ms"] = 70
        response.speech_context["status"] = "partial"
        with self.assertRaisesRegex(ValueError, "analyzers did not complete"):
            grpc_recording_observation(response, ["hello", "world"])

    def test_grpc_word_alignment_must_match_each_segment_not_just_the_full_text(self):
        from vox.grpc import vox_pb2 as wire

        response = aligned_grpc_recording(wire)
        response.segments[0].text = "Hello"
        response.segments.add(text="world.", start_ms=690, end_ms=700)
        with self.assertRaisesRegex(ValueError, "do not match their segment"):
            grpc_recording_observation(response, ["hello", "world"])

    def test_paired_client_requests_grpc_alignment_and_context_over_the_wire(self):
        import grpc

        from vox.grpc import vox_pb2 as wire, vox_pb2_grpc as services

        fixture = RecordingFixture("public.wav", b"public-fixture-audio", ["hello", "world"])
        health = Mock(spec=services.HealthServiceServicer)
        health.Health.return_value = wire.HealthResponse(status="ok")
        models = Mock(spec=services.ModelServiceServicer)
        models.List.return_value = wire.ListModelsResponse(models=[
            wire.ModelInfo(name="parakeet-stt:tdt-0.6b-v3", type="stt"),
            wire.ModelInfo(name="kokoro-tts:v1.0", type="tts"),
            wire.ModelInfo(name="chatterbox-tts-turbo:0.1.7", type="tts"),
        ])
        synthesis = Mock(spec=services.SynthesisServiceServicer)
        synthesis.ListVoices.return_value = wire.ListVoicesResponse(voices=[wire.VoiceInfo(id="af_heart", name="Heart")])

        synthesis_models = []

        def synthesize(request, _context):
            synthesis_models.append((request.model, request.voice))
            yield wire.AudioChunk(audio=struct.pack("<f", 0.1), sample_rate=24000, is_final=True)

        synthesis.Synthesize = synthesize
        transcription = Mock(spec=services.TranscriptionServiceServicer)
        transcription.Transcribe.return_value = aligned_grpc_recording(wire)

        with ThreadPoolExecutor(max_workers=1) as pool:
            server = grpc.server(pool)
            services.add_HealthServiceServicer_to_server(health, server)
            services.add_ModelServiceServicer_to_server(models, server)
            services.add_SynthesisServiceServicer_to_server(synthesis, server)
            services.add_TranscriptionServiceServicer_to_server(transcription, server)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            try:
                result = observe_grpc(f"127.0.0.1:{port}", fixture, chatterbox=True)
            finally:
                self.assertTrue(server.stop(grace=None).wait(timeout=5))

        transcription.Transcribe.assert_called_once()
        sent = transcription.Transcribe.call_args.args[0]
        self.assertEqual(sent, wire.TranscribeRequest(
            audio=fixture.audio, model="parakeet-stt:tdt-0.6b-v3", language="en",
            word_timestamps=True, speech_context=True,
        ))
        self.assertTrue(result["recording"]["matches_reference"])
        self.assertNotIn("public-fixture-audio", json.dumps(result))
        self.assertEqual(synthesis_models, [("kokoro-tts:v1.0", "af_heart"), ("chatterbox-tts-turbo:0.1.7", "")])
        self.assertEqual(result["chatterbox_speech"], {"sample_rate": 24000, "final": True})

    def test_wire_probe_cannot_accept_a_successful_wrong_http_transcript(self):
        requests = []

        class IncorrectTranscript(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(self.rfile.read(int(self.headers["Content-Length"])))
                reply = b'{"text":"a different answer"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_request(self, *args):
                return None

        fixture = RecordingFixture("public.wav", b"audio-content", ["the", "right", "answer"])
        with HTTPServer(("127.0.0.1", 0), IncorrectTranscript) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            connection = http.client.HTTPConnection(*server.server_address, timeout=5)
            try:
                with self.assertRaisesRegex(ValueError, "normalized reference"):
                    observe_recordings(connection, fixture)
            finally:
                connection.close()
                server.shutdown()
                worker.join()
        self.assertEqual(len(requests), 1)
        self.assertIn(b'name="speech_context"\r\n\r\nfalse', requests[0])

    def test_invalid_context_cannot_pass_even_with_correct_text(self):
        for invalid in (
            None,
            {"schema_version": 2, "status": "failed", "unavailable": ["speaker", "sounds"]},
            {**complete_context(), "schema_version": 2.0},
            {**complete_context(), "status": "partial", "unavailable": ["speaker"]},
            {**complete_context(), "vocal": None},
            {**complete_context(), "voice": []},
            {**complete_context(), "sounds": [{"label": "speech", "start_ms": 1, "end_ms": 3, "score": True}]},
            {**complete_context(), "emotions": [{"label": "neutral", "start_ms": 8, "end_ms": 7}]},
        ):
            with self.subTest(context=invalid), self.assertRaises(ValueError):
                recording_observation({"text": "hello", "speech_context": invalid}, ["hello"], speech_context=True)
        self.assertEqual(context_observation(complete_context())["tracks"], ["emotions", "sounds", "vocal"])

    def test_fixture_reference_pair_is_required_before_network_io(self):
        for flag in ("--fixture", "--reference"):
            with self.subTest(flag=flag), patch("sys.argv", ["contract", "capture", flag, "not-opened"]), patch(
                "sys.stderr"
            ), patch("contract.observe_http") as observe:
                with self.assertRaises(SystemExit) as result:
                    main()
                self.assertEqual(result.exception.code, 2)
                observe.assert_not_called()

    def test_reference_has_a_size_limit_and_must_contain_words(self):
        for content in (b"...\n", b"a" * (64 * 1024 + 1)):
            path = Mock()
            path.open = mock_open(read_data=content)
            with self.subTest(size=len(content)), self.assertRaises(ValueError):
                load_reference(path)
