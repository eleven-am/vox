from ctypes import CDLL, c_uint64
from time import monotonic

import AVFoundation as av
import CoreAudio as ca
import objc


def host_clock_offset():
    absolute_time = CDLL(None).mach_absolute_time
    absolute_time.argtypes = ()
    absolute_time.restype = c_uint64
    return monotonic() - av.AVAudioTime.secondsForHostTime_(absolute_time())


def register_audio_callbacks():
    host_time = b"n^" + ca.AudioTimeStamp.__typestr__
    audio_buffers = b"^" + ca.AudioBufferList.__typestr__
    callback_parameters = {
        b"initWithFormat:renderBlock:": (b"AVAudioSourceNode", 3, (b"N^Z", host_time, b"I", audio_buffers)),
        b"initWithReceiverBlock:": (b"AVAudioSinkNode", 2, (host_time, b"I", audio_buffers)),
    }
    for selector, (node, index, parameters) in callback_parameters.items():
        callback = {
            "retval": {"type": b"i"},
            "arguments": {i: {"type": encoding} for i, encoding in enumerate((b"^v", *parameters))},
        }
        objc.registerMetaDataForSelector(node, selector, {"arguments": {index: {"callable": callback}}})


def mono_pcm(audio_buffers, frame_count):
    pcm = audio_buffers[0].mData
    if len(pcm) != frame_count * 2:
        raise RuntimeError("The macOS audio device did not supply the negotiated mono PCM format")
    return pcm


class VoiceAudio:
    def __init__(self, sample_rate, capture, render):
        self.sample_rate = sample_rate
        self.capture = capture
        self.render = render
        self.engine = av.AVAudioEngine.alloc().init()
        self.source = None
        self.sink = None
        self.failure = None
        self.host_clock_offset = host_clock_offset()
        self.output_latency = 0.0

    def __enter__(self):
        register_audio_callbacks()
        try:
            self.configure_graph()
            started, error = self.engine.startAndReturnError_(None)
            if not started:
                raise RuntimeError(f"macOS could not start voice processing: {error}")
            if not self.voice_processing_enabled():
                raise RuntimeError("macOS started without echo cancellation")
            self.output_latency = self.source.outputPresentationLatency()
        except Exception:
            self.stop()
            raise
        return self

    def __exit__(self, *_):
        self.stop()

    def stop(self):
        self.engine.stop()
        for node in (self.source, self.sink):
            if node is not None and node.engine() is not None:
                self.engine.detachNode_(node)
        self.source = self.sink = None

    @property
    def active(self):
        if self.failure is not None:
            raise RuntimeError(f"macOS audio stopped: {self.failure}") from self.failure
        return self.engine.isRunning()

    def configure_graph(self):
        mic = self.engine.inputNode()
        mixer = self.engine.mainMixerNode()
        enabled, error = mic.setVoiceProcessingEnabled_error_(True, None)
        if not (enabled and self.voice_processing_enabled()):
            raise RuntimeError(f"macOS echo cancellation is unavailable: {error or 'voice processing not enabled'}")
        pcm_format = av.AVAudioFormat.alloc().initWithCommonFormat_sampleRate_channels_interleaved_(
            av.AVAudioPCMFormatInt16, self.sample_rate, 1, False
        )
        self.source = av.AVAudioSourceNode.alloc().initWithFormat_renderBlock_(pcm_format, self.render_pcm)
        self.sink = av.AVAudioSinkNode.alloc().initWithReceiverBlock_(self.capture_pcm)
        self.engine.attachNode_(self.source)
        self.engine.attachNode_(self.sink)
        self.engine.connect_to_format_(self.source, mixer, pcm_format)
        self.engine.connect_to_format_(mic, self.sink, pcm_format)

    def voice_processing_enabled(self):
        return self.engine.inputNode().isVoiceProcessingEnabled() and self.engine.outputNode().isVoiceProcessingEnabled()

    def device_time(self, stamp):
        if not stamp.mFlags & ca.kAudioTimeStampHostTimeValid:
            raise RuntimeError("macOS did not supply an audio device timestamp")
        return self.host_clock_offset + av.AVAudioTime.secondsForHostTime_(stamp.mHostTime)

    def capture_pcm(self, stamp, frame_count, audio_buffers):
        try:
            self.capture(mono_pcm(audio_buffers, frame_count), self.device_time(stamp))
        except Exception as error:
            self.failure = error
            return -50
        return 0

    def render_pcm(self, _silent, stamp, frame_count, audio_buffers):
        try:
            self.render(mono_pcm(audio_buffers, frame_count), self.device_time(stamp) + self.output_latency)
        except Exception as error:
            self.failure = error
            return -50, True
        return 0, False
