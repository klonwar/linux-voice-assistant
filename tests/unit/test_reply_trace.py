"""Verify bounded local reply recording without changing audio decisions."""

import queue
import struct
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
from pymicro_wakeword import MicroWakeWord

from linux_voice_assistant.mpv_player import MpvMediaPlayer
from linux_voice_assistant.player.state import PlayerState
from linux_voice_assistant.wake_word import reply_trace
from linux_voice_assistant.wake_word.detection import ActiveWakeWord

from .test_satellite_pipeline_stop import VoiceAssistantRequest, _event, _satellite, _sent, _wake

MODEL_ID = "Internal - MWW - Okay Nabu"
HEADER = struct.Struct("<4sQQQffHHH")
RAW = b"a" * 2048
POST = b"b" * 2240


def offer(trace, token, active=True):
    trace.begin(token)
    trace.capture(RAW, POST, active, None, 0.0, native=False, stopped=False, stop_active=True)


def test_opt_in_and_block_size(monkeypatch):
    thread = MagicMock()
    monkeypatch.setattr(reply_trace.threading, "Thread", thread)
    monkeypatch.delenv("LVA_TRIAL_REPLY_TRACE", raising=False)
    assert reply_trace.start_reply_trace(1024) is None
    monkeypatch.setenv("LVA_TRIAL_REPLY_TRACE", "1")
    assert reply_trace.start_reply_trace(1024) is None
    monkeypatch.setenv("LVA_TRIAL_REPLY_TRACE", "native")
    assert reply_trace.start_reply_trace(2048) is None
    thread.assert_not_called()
    assert reply_trace.start_reply_trace(1024) is not None
    thread.return_value.start.assert_called_once()
    thread.return_value.start.side_effect = RuntimeError
    assert reply_trace.start_reply_trace(1024) is None


def test_boundary_bypass_and_skipped_frame():
    trace = reply_trace.ReplyTrace()
    token = object()
    offer(trace, None)
    assert trace.pending.empty()
    for active, expected in [(True, b""), (True, POST), (False, POST), (True, b""), (True, POST)]:
        offer(trace, token, active)
        reply, data = trace.pending.get_nowait()
        assert reply == 2
        assert HEADER.unpack_from(data)[4:6] == (-1.0, 0.0)
        assert data[HEADER.size :] == RAW + expected
    trace.begin(token)
    offer(trace, token)
    assert trace.pending.get_nowait()[1][HEADER.size :] == RAW
    offer(trace, object())
    assert trace.pending.get_nowait()[1][HEADER.size :] == RAW


def test_overload_does_not_wait_and_exposes_gap():
    trace = reply_trace.ReplyTrace()
    token = object()
    for _ in range(65):
        offer(trace, token)
    assert trace.pending.qsize() == 64
    for i in range(64):
        assert HEADER.unpack_from(trace.pending.get_nowait()[1])[2] == i + 1
    offer(trace, token)
    data = trace.pending.get_nowait()[1]
    assert HEADER.unpack_from(data)[2] == 66
    assert data[HEADER.size :] == RAW


@pytest.mark.parametrize("raw,processed", [(RAW + b"xx", POST), (RAW, bytes(2370))])
def test_oversize_is_not_queued(raw, processed):
    trace = reply_trace.ReplyTrace()
    trace.begin(object())
    trace.capture(raw, processed, True, 0, 0, native=False, stopped=False, stop_active=False)
    assert trace.pending.empty()


def drain_writer(monkeypatch):
    trace = reply_trace.ReplyTrace()
    pending = iter([(1, RAW)] * 720 + [(2, POST), (3, RAW)])

    def drain(timeout):
        assert timeout > 0
        item = next(pending, None)
        if item is None:
            trace.failed = True
            raise queue.Empty
        return item

    monkeypatch.setattr(trace.pending, "get", drain)
    trace.write()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX container permissions")
def test_rotation_partial_replies_and_restart(monkeypatch, tmp_path):
    root = tmp_path / "trace"
    monkeypatch.setattr(reply_trace, "_ROOT", root)
    for _ in range(2):
        drain_writer(monkeypatch)
        assert not root.stat().st_mode & 0o077
        assert len(list(root.iterdir())) == 8
        assert (root / "0.bin").read_bytes() == RAW * 80
        assert (root / "1.bin").read_bytes() == POST
        assert (root / "2.bin").read_bytes() == RAW
        assert all(not f.stat().st_mode & 0o077 for f in root.iterdir())
        (root / "pending").write_bytes(b"interrupted")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX container permissions")
def test_shared_directory_is_rejected(monkeypatch, tmp_path):
    root = tmp_path / "trace"
    root.mkdir()
    root.chmod(0o777)
    monkeypatch.setattr(reply_trace, "_ROOT", root)
    drain_writer(monkeypatch)
    assert not list(root.iterdir())


def test_unsafe_destination_disables_writer(monkeypatch, tmp_path):
    path = tmp_path / "unrelated"
    path.write_bytes(b"keep")
    monkeypatch.setattr(reply_trace, "_ROOT", path)
    trace = reply_trace.ReplyTrace()
    trace.write()
    assert trace.failed
    offer(trace, object())
    assert trace.pending.empty()
    assert path.read_bytes() == b"keep"


def make_reply(tmp_path, transition, monkeypatch):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True, audio_input_channels=1, wake_word_1_threshold=0.85)
    state = satellite.state
    state.satellite = satellite
    state.preferences.mic_noise_suppression = 2
    model = MagicMock(spec=MicroWakeWord, wake_word="Okay Nabu")
    model.process_streaming_prob.side_effect = [0.0, 0.95 if transition == "native" else 0.69, 0.0]
    word = ActiveWakeWord(MODEL_ID, 0, model)
    state.available_wake_words = {}
    state.wake_words = {word.id: model}
    state.active_wake_words = {word.id}
    state.wake_words_changed = False
    _wake(satellite)
    _event(satellite, "RUN_START")
    backend = MagicMock()
    backend.state.return_value = PlayerState.PLAYING
    backend.reply_progressing.side_effect = lambda: backend.state() == PlayerState.PLAYING
    monkeypatch.setattr("linux_voice_assistant.mpv_player.LibMpvPlayer", lambda **kwargs: backend)
    state.tts_player = MpvMediaPlayer()
    _event(satellite, "TTS_END", url="reply")
    _event(satellite, "RUN_END")
    assert satellite.pipeline.reply_token is not None
    state.stop_word = MagicMock()
    state.stop_word.process_streaming_prob.side_effect = [0.0, 0.97 if transition == "stop" else 0.1, 0.0]
    return state, word, backend


def frames(state, backend, transition):
    if transition == "unmute":
        state.muted = False
    if transition == "start":
        backend.state.return_value = PlayerState.PLAYING
    yield np.zeros(1024, dtype=np.float32)
    if transition == "mute":
        state.muted = True
    elif transition == "end":
        state.satellite = None
    elif transition == "stalled":
        assert backend.state() == PlayerState.PLAYING
        backend.reply_progressing.side_effect = None
        backend.reply_progressing.return_value = False
    elif transition == "chime":
        state.tts_player.play("volume-step.wav")
        assert state.satellite.pipeline.reply_token is not None
    elif transition in ("pause", "error", "loading"):
        backend.state.return_value = {"pause": PlayerState.PAUSED, "error": PlayerState.ERROR, "loading": PlayerState.LOADING}[transition]
    yield np.full(1024, 0.5, dtype=np.float32)
    if transition == "chime":
        backend.state.return_value = PlayerState.IDLE
        yield np.zeros(1024, dtype=np.float32)
    raise KeyboardInterrupt


@pytest.mark.parametrize("transition", ["mute", "unmute", "start", "end", "native", "stop", "subthreshold", "chime", "stalled", "pause", "error", "loading"])
def test_audio_loop_records_only_stable_replies(tmp_path, monkeypatch, transition):
    monkeypatch.setitem(sys.modules, "soundcard", MagicMock())
    from linux_voice_assistant import __main__ as main

    state, word, backend = make_reply(tmp_path, transition, monkeypatch)
    state.muted = transition == "unmute"
    if transition == "start":
        backend.state.return_value = PlayerState.LOADING
    trace = enable_trace(monkeypatch, tmp_path)
    state.satellite.send_messages.reset_mock()
    monkeypatch.setattr(main, "select_active_wake_words", lambda state: [word])
    monkeypatch.setattr(main, "apply_sensitivities", MagicMock())
    frontend = MagicMock()
    frontend.return_value.process_streaming.return_value = [np.zeros(1)]
    monkeypatch.setattr(main, "MicroWakeWordFeatures", frontend)
    webrtc = MagicMock()
    webrtc.return_value.process.side_effect = [b"x" * 1920, POST, POST]
    monkeypatch.setattr(main, "WebRTCProcessor", webrtc)

    recorder = MagicMock()
    recorder.return_value.__enter__.return_value.record.side_effect = frames(state, backend, transition)
    monkeypatch.setattr(main, "ReconnectingRecorder", recorder)
    with pytest.raises(KeyboardInterrupt):
        main.process_audio(state, MagicMock(), 1024, MagicMock())
    if transition == "chime":
        assert frontend.return_value.process_streaming.call_count == 3
    check_trace(trace, transition, webrtc, frontend)
    if transition in ("native", "stop", "subthreshold"):
        starts = [m for m in _sent(state.satellite) if isinstance(m, VoiceAssistantRequest) and m.start]
        assert len(starts) == int(transition == "native")
        assert backend.stop.called == (transition != "subthreshold")


def enable_trace(monkeypatch, tmp_path):
    monkeypatch.setenv("LVA_TRIAL_REPLY_TRACE", "native")
    path = tmp_path / "retired.npz"
    axis = np.eye(15)[0]
    np.savez(path, wake0=-axis, wake1=np.tile(axis, (57, 1)), wake2=np.tile(axis, (42, 1)))
    monkeypatch.setenv("LVA_TRIAL_WAKE_PROFILE", str(path))
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("unexpected profile load"))
    trace = reply_trace.ReplyTrace()
    monkeypatch.setattr(reply_trace, "ReplyTrace", lambda: trace)
    monkeypatch.setattr(reply_trace.threading, "Thread", MagicMock())
    return trace


def check_trace(trace, transition, webrtc, frontend):
    if transition in ("unmute", "start"):
        assert trace.pending.get_nowait()[1][HEADER.size :] == webrtc.return_value.process.call_args.args[0]
        assert trace.pending.empty()
        return
    assert trace.pending.get_nowait()[1][HEADER.size :] == bytes(2048)
    if transition in ("mute", "end", "chime", "stalled", "pause", "error", "loading"):
        assert trace.pending.empty()
        return
    data = trace.pending.get_nowait()[1]
    assert data[HEADER.size :] == webrtc.return_value.process.call_args.args[0] + POST
    assert frontend.return_value.process_streaming.call_args.args == (POST,)
    header = HEADER.unpack_from(data)
    assert header[4] == pytest.approx(0.95 if transition == "native" else 0.69)
    assert bool(header[6] & 8) == (transition == "native")
    assert bool(header[6] & 16) == (transition == "stop")
    assert header[6] & 0b100110 == 0
    if transition == "stop":
        assert header[5] == pytest.approx(0.97)


def test_two_records_decode_without_fixed_offsets():
    trace = reply_trace.ReplyTrace()
    token = object()
    offer(trace, token)
    offer(trace, token)
    data = b"".join(trace.pending.get_nowait()[1] for _ in range(2))
    offset = 0
    for sequence, processed in enumerate((b"", POST), start=1):
        magic, _, seq, reply, _, _, flags, n, m = HEADER.unpack_from(data, offset)
        assert (magic, seq, reply, flags, n, m) == (b"LVT2", sequence, 1, 65, len(RAW), len(processed))
        offset += HEADER.size
        assert data[offset : offset + n] == RAW
        offset += n
        assert data[offset : offset + m] == processed
        offset += m
    assert offset == len(data)
