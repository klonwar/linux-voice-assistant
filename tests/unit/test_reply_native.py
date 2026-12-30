"""Speaker-independent wake detection during Standard spoken replies."""

import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
from pymicro_wakeword import MicroWakeWord

from linux_voice_assistant.wake_word.detection import ActiveWakeWord

from .test_satellite_pipeline_stop import VoiceAssistantAudio, VoiceAssistantRequest, _event, _reset, _satellite, _sent, _wake

MODEL_ID = "Internal - MWW - Okay Nabu"


def _make_reply(tmp_path, peak, expected):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True, audio_input_channels=1, wake_word_1_threshold=0.85)
    state = satellite.state
    state.satellite = satellite
    model = MagicMock(spec=MicroWakeWord, wake_word="Okay Nabu")
    model.process_streaming_prob.return_value = peak
    word = ActiveWakeWord(MODEL_ID, 0, model)
    words = [word]
    if expected == "Other":
        second = MagicMock(spec=MicroWakeWord, wake_word="Other")
        second.process_streaming_prob.return_value = 0.98
        words.append(ActiveWakeWord("Other", 1, second))
    state.available_wake_words = {}
    state.wake_words = {w.id: w.model for w in words}
    state.active_wake_words = set(state.wake_words)
    _wake(satellite)
    _event(satellite, "RUN_START")
    _event(satellite, "TTS_END", url="reply")
    _event(satellite, "RUN_END")
    token = satellite.pipeline.reply_token
    assert token is not None
    state.muted = True
    assert satellite.pipeline.reply_token is None
    state.muted = False
    state.wake_words_changed = False
    _reset(satellite)
    return satellite, words, token


@pytest.mark.parametrize("peak,stop,expected", [(0.69, False, None), (0.55, True, None), (0.3, False, None), (0.96, False, MODEL_ID), (0.55, False, "Other")])
def test_reply_audio_loop(tmp_path, monkeypatch, peak, stop, expected):
    monkeypatch.setitem(sys.modules, "soundcard", MagicMock())
    from linux_voice_assistant import __main__ as main

    path = tmp_path / "legacy.npz"
    axis = np.eye(15)[0]
    np.savez(path, wake0=-axis, wake1=np.tile(axis, (57, 1)), wake2=np.tile(axis, (42, 1)))
    monkeypatch.setenv("LVA_TRIAL_WAKE_PROFILE", str(path))
    load = MagicMock(wraps=np.load)
    monkeypatch.setattr(np, "load", load)
    satellite, words, token = _make_reply(tmp_path, peak, expected)
    state = satellite.state
    recorder = MagicMock()
    recorder.return_value.__enter__.return_value.record.side_effect = [np.zeros(16000, dtype=np.float32), KeyboardInterrupt]
    monkeypatch.setattr(main, "ReconnectingRecorder", recorder)
    monkeypatch.setattr(main, "select_active_wake_words", lambda state: words)
    monkeypatch.setattr(main, "apply_sensitivities", MagicMock())
    frontend = MagicMock()
    frontend.return_value.process_streaming.return_value = [np.zeros(1)]
    monkeypatch.setattr(main, "MicroWakeWordFeatures", frontend)
    monkeypatch.setattr(main, "process_stop_word", lambda *args: (stop, True))
    with pytest.raises(KeyboardInterrupt):
        main.process_audio(state, MagicMock(), 16000, MagicMock())
    load.assert_not_called()
    words[0].model.process_streaming_prob.assert_called_once()
    assert [m.wake_word_phrase for m in _sent(satellite) if isinstance(m, VoiceAssistantRequest) and m.start] == ([expected] if expected else [])
    assert [m.data for m in _sent(satellite) if isinstance(m, VoiceAssistantAudio)] == ([bytes(32000)] if expected else [])
    if expected or stop:
        assert state.tts_player.stop_calls == 1
    else:
        assert satellite.pipeline.reply_token is token
