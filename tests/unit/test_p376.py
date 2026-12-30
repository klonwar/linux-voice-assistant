"""P376 decisions and Standard reply dispatch."""

import struct
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from linux_voice_assistant.wake_word import reply_detector
from linux_voice_assistant.wake_word.reply_detector import decide
from linux_voice_assistant.wake_word.reply_trace import ReplyTrace

from .test_reply_native import MODEL_ID, _make_reply
from .test_satellite_pipeline_stop import VoiceAssistantRequest, _sent


def test_p376_confirmation_and_stop_priority():
    history = np.zeros((13, 7))
    history[-6:] = [0.04, 0, 1, 0.84, 0, 0, 0]
    assert decide(history) == 0
    history[-7, 2] = 1
    assert decide(history) == 1
    history[-1, 1] = 0.6
    assert decide(history) == 2
    history.fill(0)
    history[-5:] = [0, 0.01, 1, 0, 0, 0.96, 0.85]
    assert decide(history) == 2
    history[-5, 2] = 0.5
    assert decide(history) == 0


def test_trial_disabled(monkeypatch):
    monkeypatch.delenv("LVA_TRIAL_P376", raising=False)
    factory = MagicMock()
    monkeypatch.setattr(reply_detector, "ReplyDetector", factory)
    assert reply_detector.load_trial(1024) is None
    factory.assert_not_called()


@pytest.mark.parametrize(
    "case", [(1, True, 2, "wake"), (2, True, 2, "stop"), (0, True, 2, "none"), (1, False, 2, "none"), (0, True, 1, "native"), (0, True, 2, "agc"), (0, True, 2, "multi"), (0, True, 2, "failure")]
)
def test_trial_loop(tmp_path, monkeypatch, case):
    action, playing, ns, expected = case
    monkeypatch.setitem(sys.modules, "soundcard", MagicMock())
    from linux_voice_assistant import __main__ as main

    satellite, words, token = _make_reply(tmp_path, 0.96, "Other" if expected == "multi" else None)
    state = satellite.state
    state.preferences.mic_auto_gain = int(expected == "agc")
    state.preferences.mic_noise_suppression = ns
    monkeypatch.setattr(state.tts_player, "is_playing_reply", MagicMock(side_effect=[True, True, playing]), raising=False)
    monkeypatch.setattr(main, "ReconnectingRecorder", _one_block_recorder())
    trial = MagicMock()
    trial.process.side_effect = lambda current, _frames: action if current is token else None
    if expected == "failure":
        network = MagicMock()
        network.run.side_effect = RuntimeError("test failure")
        monkeypatch.setattr(reply_detector, "_Network", lambda *_args: network)
        monkeypatch.setattr(reply_detector, "MicroWakeWord", MagicMock())
        trial = reply_detector.ReplyDetector(tmp_path)
        trial.wake.process_streaming_prob.return_value = 0.0
    trace = ReplyTrace()
    monkeypatch.setattr(main, "load_trial", lambda _: trial)
    monkeypatch.setattr(main, "start_reply_trace", lambda _: trace)

    monkeypatch.setattr(main, "select_active_wake_words", lambda _: words)
    monkeypatch.setattr(main, "apply_sensitivities", MagicMock())
    monkeypatch.setattr(main, "process_stop_word", lambda *args: (False, True))
    with pytest.raises(KeyboardInterrupt):
        main.process_audio(state, MagicMock(), 1024, MagicMock())
    if expected == "failure":
        network.run.assert_called_once()
        assert trial.failed and trial.process(token, []) is None
        network.run.assert_called_once()
    else:
        assert trial.process.call_count == 1
    if expected == "stop":
        assert struct.unpack_from("<4sQQQffH", trace.pending.get_nowait()[1])[-1] & 80 == 16
    assert [m.wake_word_phrase for m in _sent(satellite) if isinstance(m, VoiceAssistantRequest) and m.start] == ([MODEL_ID] if expected not in ("stop", "none") else [])
    assert state.tts_player.stop_calls == int(expected != "none")


def _one_block_recorder():
    recorder = MagicMock()
    recorder.return_value.__enter__.return_value.record.side_effect = [np.zeros(1024, dtype=np.float32), KeyboardInterrupt]
    return recorder
