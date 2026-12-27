"""Stopping the voice pipeline in every phase (satellite.pipeline.stop_listening(), used by stop_pipeline and listening_stop)."""

import logging
import sys
from unittest.mock import MagicMock, call

import numpy as np
import pytest
from aioesphomeapi.api_pb2 import VoiceAssistantAnnounceRequest, VoiceAssistantAudio, VoiceAssistantRequest  # type: ignore[attr-defined]
from aioesphomeapi.model import VoiceAssistantEventType

from linux_voice_assistant.peripheral_api import LVAEvent

from .conftest import make_satellite

ABORT = VoiceAssistantRequest(start=False)
ENDED_SOUND = "/sounds/pipeline_ended_low.flac"


@pytest.fixture(name="timer")
def timer_fixture(monkeypatch):
    timer = MagicMock()
    monkeypatch.setattr("linux_voice_assistant.pipeline.standard.threading.Timer", timer)
    return timer


class _Player:
    """Assistant player that, like MpvMediaPlayer, invokes the pending done callback on stop() and drops it afterwards."""

    def __init__(self):
        self.played = []
        self.replies = []
        self.callback = None
        self.stop_calls = 0

    def play(self, url, done_callback=None, *, reply=False):
        self.played.append(url)
        if reply:
            self.replies.append(url)
        self.callback = done_callback

    def stop(self):
        self.stop_calls += 1
        callback = self.callback
        try:
            if callback is not None:
                callback()
        finally:
            self.callback = None

    def finish(self):
        callback, self.callback = self.callback, None
        if callback is not None:
            callback()


def _satellite(tmp_path, **state_overrides):
    satellite = make_satellite(tmp_path, state_overrides)
    satellite.state.tts_player = _Player()
    satellite.send_messages = MagicMock()
    satellite.pipeline._emit = MagicMock()
    satellite.state.wake_words = {"Internal - MWW - Hey Jarvis": MagicMock()}
    satellite.state.active_wake_words = {"Internal - MWW - Hey Jarvis"}
    return satellite


def _start_by_button(satellite):
    satellite.pipeline.start_listening()
    satellite.state.tts_player.finish()
    _reset(satellite)


def _reset(satellite):
    satellite.state.tts_player.played.clear()
    satellite.send_messages.reset_mock()
    satellite.pipeline._emit.reset_mock()


def _sent(satellite):
    return [message for sent in satellite.send_messages.call_args_list for message in sent.args[0]]


def _assert_ended_with_the_sound(satellite):
    """The stop plays the pipeline ended sound and goes idle when it has finished."""
    player = satellite.state.tts_player
    assert player.played == [ENDED_SOUND]
    assert satellite.pipeline.active
    satellite.pipeline._emit.assert_not_called()

    player.finish()

    assert not satellite.pipeline.active
    satellite.pipeline._emit.assert_called_once_with(LVAEvent.IDLE)
    assert call.unduck(owner="conversation") in satellite.state.ducking.calls.mock_calls


def test_stop_while_listening_aborts_the_run(tmp_path):
    satellite = _satellite(tmp_path)
    _start_by_button(satellite)

    satellite.pipeline.stop_listening()

    assert _sent(satellite) == [ABORT]
    assert not satellite.pipeline._is_streaming_audio
    _assert_ended_with_the_sound(satellite)


def test_stop_while_listening_logs_the_abort(tmp_path, caplog):
    satellite = _satellite(tmp_path)
    _start_by_button(satellite)

    with caplog.at_level(logging.DEBUG):
        satellite.pipeline.stop_listening()

    assert "Aborting the run in Home Assistant (streaming audio: True)" in caplog.text
    assert "Playing pipeline ended sound after the stop" in caplog.text
    assert "Pipeline stopped manually (abort_run)" in caplog.text


def test_stop_without_pipeline_ended_sound_goes_idle_at_once(tmp_path):
    satellite = _satellite(tmp_path, pipeline_ended_sound="")
    _start_by_button(satellite)

    satellite.pipeline.stop_listening()

    assert satellite.state.tts_player.played == []
    assert not satellite.pipeline.active
    satellite.pipeline._emit.assert_called_once_with(LVAEvent.IDLE)


def test_stop_while_thinking_aborts_the_run_and_ignores_its_reply(tmp_path):
    satellite = _satellite(tmp_path)
    _start_by_button(satellite)
    satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {"url": "http://tts"})
    satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_END, {"text": "hello"})
    satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_INTENT_START, {})
    _reset(satellite)

    satellite.pipeline.stop_listening()
    satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_TTS_END, {"url": "http://tts"})
    satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})

    assert _sent(satellite) == [ABORT]
    assert not satellite.pipeline._run_aborted
    _assert_ended_with_the_sound(satellite)


def test_events_of_the_stopped_run_are_logged_as_ignored(tmp_path, caplog):
    satellite = _satellite(tmp_path)
    _start_by_button(satellite)
    satellite.pipeline.stop_listening()

    with caplog.at_level(logging.DEBUG):
        satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_TTS_END, {"url": "http://tts"})

    assert "Ignoring voice event VOICE_ASSISTANT_TTS_END of the run that was stopped" in caplog.text


def test_next_run_is_handled_after_a_stopped_run(tmp_path):
    satellite = _satellite(tmp_path)
    _start_by_button(satellite)
    satellite.pipeline.stop_listening()
    satellite.state.tts_player.finish()
    _reset(satellite)

    satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {"url": "http://tts"})
    satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_TTS_END, {"url": "http://tts"})

    assert not satellite.pipeline._run_aborted
    assert satellite.state.tts_player.played == ["http://tts"]
    assert satellite.state.tts_player.replies == ["http://tts"]


def test_stop_during_the_wake_sound_of_a_button_start_does_not_listen(tmp_path, caplog):
    satellite = _satellite(tmp_path)
    satellite.pipeline.start_listening()
    _reset(satellite)

    with caplog.at_level(logging.DEBUG):
        satellite.pipeline.stop_listening()

    satellite.send_messages.assert_not_called()
    assert not satellite.pipeline._is_streaming_audio
    assert "Skipping listening after the wakeup sound: the pipeline was stopped while it played" in caplog.text
    assert "Pipeline stopped manually (skip_listening)" in caplog.text
    _assert_ended_with_the_sound(satellite)


def test_stop_during_the_wake_sound_does_not_listen(tmp_path):
    satellite = _satellite(tmp_path)
    satellite.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"))
    _reset(satellite)

    satellite.pipeline.stop_listening()

    satellite.send_messages.assert_not_called()
    _assert_ended_with_the_sound(satellite)


def test_stop_during_the_wake_sound_while_listening_aborts_the_run(tmp_path):
    satellite = _satellite(tmp_path, listen_during_wake_sound=True)
    satellite.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"))
    _reset(satellite)

    satellite.pipeline.stop_listening()

    assert _sent(satellite) == [ABORT]
    assert satellite.state.tts_player.stop_calls == 1
    _assert_ended_with_the_sound(satellite)


def test_stop_during_the_reply_does_not_abort_the_run_nor_play_the_ended_sound(tmp_path):
    satellite = _satellite(tmp_path)
    _start_by_button(satellite)
    satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {"url": "http://tts"})
    satellite.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_INTENT_PROGRESS, {"tts_start_streaming": "1"})
    _reset(satellite)

    satellite.pipeline.stop_listening()

    assert ABORT not in _sent(satellite)
    assert any(type(message).__name__ == "VoiceAssistantAnnounceFinished" for message in _sent(satellite))
    assert ENDED_SOUND not in satellite.state.tts_player.played


def test_stop_before_a_follow_up_skips_it(tmp_path, timer):
    satellite = _satellite(tmp_path)
    satellite.pipeline._continue_conversation = True
    satellite.pipeline._tts_finished()
    _reset(satellite)

    satellite.pipeline.stop_listening()
    timer.call_args.args[1]()

    satellite.send_messages.assert_not_called()
    _assert_ended_with_the_sound(satellite)


def test_follow_up_skipped_by_a_stop_is_logged(tmp_path, timer, caplog):
    satellite = _satellite(tmp_path)
    satellite.pipeline._continue_conversation = True
    satellite.pipeline._tts_finished()
    satellite.pipeline.stop_listening()

    with caplog.at_level(logging.DEBUG):
        timer.call_args.args[1]()

    assert "Skipping continued conversation: the pipeline was stopped during the settle delay" in caplog.text


def test_stop_during_the_follow_up_sound_does_not_listen(tmp_path, timer):
    satellite = _satellite(tmp_path, continue_conversation_sound="/sounds/continued.flac", continue_conversation_sound_enabled=True)
    satellite.pipeline._continue_conversation = True
    satellite.pipeline._tts_finished()
    timer.call_args.args[1]()
    _reset(satellite)

    satellite.pipeline.stop_listening()

    satellite.send_messages.assert_not_called()
    _assert_ended_with_the_sound(satellite)


def test_stop_while_listening_for_a_follow_up_aborts_the_run(tmp_path, timer):
    satellite = _satellite(tmp_path)
    satellite.pipeline._continue_conversation = True
    satellite.pipeline._tts_finished()
    timer.call_args.args[1]()
    satellite.send_messages.reset_mock()

    satellite.pipeline.stop_listening()

    assert _sent(satellite) == [ABORT]


def test_stop_when_idle_sends_nothing(tmp_path):
    satellite = _satellite(tmp_path)

    satellite.pipeline.stop_listening()

    satellite.send_messages.assert_not_called()
    satellite.pipeline._emit.assert_not_called()
    assert satellite.state.tts_player.played == []


def test_stop_after_a_run_without_end_sends_nothing(tmp_path):
    satellite = _satellite(tmp_path)
    satellite.pipeline._run_requested = True

    satellite.pipeline.stop_listening()

    satellite.send_messages.assert_not_called()


def test_stop_during_the_ended_sound_goes_idle(tmp_path):
    satellite = _satellite(tmp_path)
    _start_by_button(satellite)
    satellite.pipeline.stop_listening()
    satellite.pipeline._emit.reset_mock()

    satellite.pipeline.stop_listening()

    assert not satellite.pipeline.active
    satellite.pipeline._emit.assert_called_once_with(LVAEvent.IDLE)


def test_button_start_plays_the_start_listening_sound(tmp_path):
    satellite = _satellite(tmp_path)

    satellite.pipeline.start_listening()

    assert satellite.state.tts_player.played == [satellite.state.start_listening_sound]
    satellite.send_messages.assert_not_called()


def test_button_start_waits_for_the_start_listening_sound_with_listen_during_wake_sound(tmp_path):
    satellite = _satellite(tmp_path, listen_during_wake_sound=True)

    satellite.pipeline.start_listening()

    assert satellite.state.tts_player.played == [satellite.state.start_listening_sound]
    assert _sent(satellite) == []
    assert not satellite.pipeline._is_streaming_audio

    satellite.state.tts_player.finish()

    assert _sent(satellite)[0].start
    assert _sent(satellite)[0].wake_word_phrase == ""
    assert satellite.pipeline._is_streaming_audio
    satellite.pipeline._emit.assert_called_once_with(LVAEvent.LISTENING)


@pytest.mark.parametrize("interrupt", [False, True])
def test_disconnect_during_the_wake_sound_goes_idle_without_the_ended_sound(tmp_path, interrupt):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=interrupt)
    satellite.state.connections.append(satellite)
    satellite.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"))
    _reset(satellite)

    satellite.connection_lost(None)

    satellite.send_messages.assert_not_called()
    assert satellite.state.tts_player.played == []
    assert call(LVAEvent.IDLE) in satellite.pipeline._emit.call_args_list
    assert call(LVAEvent.LISTENING) not in satellite.pipeline._emit.call_args_list


def _event(satellite, name, **data):
    satellite.pipeline.handle_voice_event(VoiceAssistantEventType["VOICE_ASSISTANT_" + name], data)


def _wake(satellite, phrase="Okay Nabu"):
    satellite.pipeline.wakeup(MagicMock(wake_word=phrase))


@pytest.mark.parametrize("phase", ["recording", "thinking", "streaming", "reply"])
def test_wake_replaces_one_turn_without_old_reply_or_idle(tmp_path, phase):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True)
    player = satellite.state.tts_player
    satellite.state.timer_alarm.stop_ringing = MagicMock(wraps=satellite.state.timer_alarm.stop_ringing)
    _wake(satellite)
    _event(satellite, "RUN_START", url="old")
    satellite.pipeline.handle_audio(b"previous")
    if phase != "recording":
        _event(satellite, "STT_END", text="Rome")
        _event(satellite, "INTENT_START")
    if phase in ("streaming", "reply"):
        _event(satellite, "INTENT_PROGRESS", tts_start_streaming="1")
        _event(satellite, "INTENT_END", continue_conversation="1")
        assert player.played[-1] == "old"
    if phase == "reply":
        _event(satellite, "RUN_END")
    callback = player.callback
    _reset(satellite)
    _wake(satellite)
    if callback:
        callback()
    _event(satellite, "TTS_END", url="stale")
    _event(satellite, "RUN_END")
    _event(satellite, "TTS_END", url="also stale")
    satellite.pipeline.handle_audio(b"lights", b"raw")
    messages = _sent(satellite)
    assert [m.start for m in messages if isinstance(m, VoiceAssistantRequest)] == ([True] if phase == "reply" else [False, True])
    assert messages[-2].wake_word_phrase == "Okay Nabu"
    assert (messages[-1].data, messages[-1].data2) == (b"lights", b"raw")
    assert player.played == []
    assert player.stop_calls == 1
    assert satellite.pipeline._emit.call_args_list == [call(LVAEvent.WAKE_WORD_DETECTED, None), call(LVAEvent.LISTENING)]
    _event(satellite, "RUN_START")
    _event(satellite, "TTS_END", url="new")
    _event(satellite, "RUN_END")
    player.finish()
    assert player.played == ["new"]
    assert not satellite.pipeline.active
    satellite.pipeline._emit.assert_called_with(LVAEvent.IDLE)
    satellite.state.timer_alarm.stop_ringing.assert_called_once_with(report_idle=False)


def test_latest_pending_wake_keeps_only_its_audio(tmp_path):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True)
    _wake(satellite, "A")
    _wake(satellite, "B")
    satellite.pipeline.handle_audio(b"B")
    _wake(satellite, "C")
    satellite.pipeline.handle_audio(b"C1", b"raw")
    satellite.pipeline.handle_audio(b"C2")
    assert len(_sent(satellite)) == 1
    _event(satellite, "RUN_START", url="A")
    _event(satellite, "RUN_END")
    assert len(_sent(satellite)) == 1
    satellite.pipeline.handle_audio(b"C3")
    _event(satellite, "RUN_START", url="C")
    first, abort, latest, *audio = _sent(satellite)
    assert (first.wake_word_phrase, abort, latest.wake_word_phrase) == ("A", ABORT, "C")
    assert [frame.data for frame in audio] == [b"C1", b"C2", b"C3"]
    assert audio[0].data2 == b"raw"


@pytest.mark.parametrize("action", ["mute", "reset", "stop_listening", "overflow"])
def test_cancel_pending_wake_discards_audio(tmp_path, action):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True, pipeline_ended_sound="")
    _wake(satellite)
    _wake(satellite)
    satellite.pipeline.handle_audio(b"private")
    _reset(satellite)
    if action == "overflow":
        satellite.pipeline.handle_audio(bytes(64000))
    else:
        getattr(satellite.pipeline, action)()
    if action != "reset":
        _event(satellite, "RUN_START")
        _event(satellite, "TTS_END", url="old")
    assert _sent(satellite) == ([] if action == "reset" else [ABORT])
    assert not satellite.pipeline.active
    assert satellite.state.tts_player.played == []


def test_interruption_invalidates_follow_up(tmp_path, timer):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True)
    satellite.pipeline._continue_conversation = True
    satellite.pipeline._tts_finished()
    delayed = timer.call_args.args[1]
    _reset(satellite)
    _wake(satellite)
    delayed()
    assert len(_sent(satellite)) == 1
    assert _sent(satellite)[0].wake_word_phrase == "Okay Nabu"


def test_wake_does_not_replace_by_default_or_when_muted_or_announcing(tmp_path):
    satellite = _satellite(tmp_path, listen_during_wake_sound=True)
    _wake(satellite)
    _reset(satellite)
    _wake(satellite)
    satellite.state.interrupt_on_wake_word = True
    satellite.state.muted = True
    _wake(satellite)
    satellite.state.muted = False
    satellite.pipeline._announce_ducking = True
    _wake(satellite)
    assert _sent(satellite) == []
    assert satellite.state.tts_player.stop_calls == 0


def test_interruption_during_initial_chime_cannot_start_twice(tmp_path):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True)
    _wake(satellite)
    callback = satellite.state.tts_player.callback
    _wake(satellite)
    callback()
    assert len(_sent(satellite)) == 1
    assert _sent(satellite)[0].start
    assert satellite.state.tts_player.played == [satellite.state.wakeup_sound]


def test_detection_frame_belongs_only_to_replacement(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "soundcard", MagicMock())
    from linux_voice_assistant import __main__ as main

    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True, audio_input_channels=1)
    _wake(satellite)
    _event(satellite, "RUN_START")
    _reset(satellite)
    recorder = MagicMock()
    frames = [np.full(160, level, dtype=np.float32) for level in (0.1, 0.2, 0.3)]
    recorder.return_value.__enter__.return_value.record.side_effect = [*frames, KeyboardInterrupt]
    monkeypatch.setattr(main, "ReconnectingRecorder", recorder)
    monkeypatch.setattr(main, "select_active_wake_words", lambda state: [])
    monkeypatch.setattr(main, "MicroWakeWordFeatures", MagicMock())
    monkeypatch.setattr(main, "process_stop_word", lambda *args: (False, False))
    words = [(MagicMock(wake_word=phrase), None) for phrase in ("first", "second")]
    detector = MagicMock(side_effect=[([], None), (words, main.time.monotonic())])
    monkeypatch.setattr(main, "process_wake_words", detector)
    with pytest.raises(KeyboardInterrupt):
        main.process_audio(satellite.state, MagicMock(), 160, MagicMock())
    old, abort, start, boundary, live = [message for message in _sent(satellite) if isinstance(message, (VoiceAssistantAudio, VoiceAssistantRequest))]
    assert abort == ABORT
    assert start.start and start.wake_word_phrase == "first"
    assert [msg.data for msg in (old, boundary, live)] == [main._float_to_pcm16(frame, 1.0) for frame in frames]
    assert boundary.data2 == boundary.data
    assert detector.call_count == 2


@pytest.mark.parametrize("timer_ringing", [False, True])
def test_interruptible_disconnect_releases_only_speech(tmp_path, timer_ringing):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True)
    state = satellite.state
    state.connections.append(satellite)
    _wake(satellite)
    _event(satellite, "RUN_START")
    _event(satellite, "TTS_END", url="speech")
    _event(satellite, "RUN_END")
    assert state.stop_word_requests.active
    if timer_ringing:
        state.timer_alarm.add_switch_timer()
    satellite.connection_lost(None)
    assert state.stop_word_requests.active == timer_ringing
    assert state.timer_alarm.ringing == timer_ringing
    state.stop_word_requests.handle_detection()
    assert not state.stop_word_requests.active
    assert not state.timer_alarm.ringing


def test_pending_start_does_not_overtake_queued_audio(tmp_path):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True)
    _wake(satellite)
    queued = []
    wire = []
    satellite.send_messages.side_effect = queued.extend
    satellite.pipeline.handle_audio(b"previous")
    _wake(satellite)
    satellite.pipeline.handle_audio(b"boundary")
    satellite.send_messages.side_effect = wire.extend
    _event(satellite, "RUN_START")
    assert not wire
    satellite.send_messages.side_effect = queued.extend
    satellite.pipeline.handle_audio(b"next")
    wire.extend(queued)
    assert len(wire) == 5
    assert wire[0].data == b"previous"
    assert wire[1] == ABORT
    assert wire[2].start
    assert (wire[3].data, wire[4].data) == (b"boundary", b"next")


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("ringing", [False, True])
def test_spoken_stop_ends_interruptible_reply(tmp_path, timer, streaming, ringing):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True)
    state = satellite.state
    _wake(satellite)
    _event(satellite, "RUN_START", url="story")
    _event(satellite, "INTENT_PROGRESS", tts_start_streaming="1")
    if not streaming:
        _event(satellite, "INTENT_END", continue_conversation="1")
        _event(satellite, "RUN_END")
    if ringing:
        state.timer_alarm.add_switch_timer()
    callback = state.tts_player.callback
    _reset(satellite)

    state.stop_word_requests.handle_detection()
    callback()
    _event(satellite, "INTENT_END", continue_conversation="1")
    _event(satellite, "TTS_END", url="stale")
    _event(satellite, "RUN_END")
    satellite.pipeline.handle_audio(b"private")

    assert [type(msg).__name__ for msg in _sent(satellite)] == (["VoiceAssistantRequest"] if streaming else []) + ["VoiceAssistantAnnounceFinished"]
    if streaming:
        assert _sent(satellite)[0] == ABORT
    assert satellite.pipeline._emit.call_args_list == [call(LVAEvent.TTS_FINISHED), call(LVAEvent.IDLE)]
    assert not satellite.pipeline.active
    assert not state.stop_word_requests.active
    assert not state.timer_alarm.ringing
    assert state.tts_player.played == []
    assert state.tts_player.stop_calls == 1
    assert call.unduck(owner="conversation") in state.ducking.calls.mock_calls
    timer.assert_not_called()

    _wake(satellite)
    _event(satellite, "RUN_START")
    _event(satellite, "TTS_END", url="fresh")
    assert state.tts_player.played[-1] == "fresh"


@pytest.mark.parametrize("finish", ["natural", "peripheral", "default_stop"])
def test_other_reply_endings_preserve_follow_up(tmp_path, timer, finish):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=finish != "default_stop", listen_during_wake_sound=True)
    _wake(satellite)
    _event(satellite, "RUN_START")
    _event(satellite, "INTENT_END", continue_conversation="1")
    _event(satellite, "TTS_END", url="question")
    _event(satellite, "RUN_END")
    _reset(satellite)
    if finish == "natural":
        satellite.state.tts_player.finish()
    elif finish == "peripheral":
        satellite.pipeline.stop_listening()
    else:
        satellite.state.stop_word_requests.handle_detection()
    timer.call_args.args[1]()
    assert [m.start for m in _sent(satellite) if isinstance(m, VoiceAssistantRequest)] == [True]


def test_late_spoken_stop_does_not_cancel_natural_follow_up(tmp_path, timer):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True)
    state = satellite.state
    state.stop_word_requests.request = MagicMock(wraps=state.stop_word_requests.request)
    _wake(satellite)
    _event(satellite, "RUN_START")
    _event(satellite, "INTENT_END", continue_conversation="1")
    _event(satellite, "TTS_END", url="question")
    delayed_stop = state.stop_word_requests.request.call_args.args[1]
    _event(satellite, "RUN_END")
    _reset(satellite)
    state.tts_player.finish()
    delayed_stop()
    timer.call_args.args[1]()
    assert [type(msg).__name__ for msg in _sent(satellite)] == ["VoiceAssistantAnnounceFinished", "VoiceAssistantRequest"]
    assert _sent(satellite)[1].start
    assert state.tts_player.stop_calls == 0


@pytest.mark.parametrize("reply_first", [False, True])
def test_spoken_stop_tracks_replaced_playback(tmp_path, reply_first):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True)
    state = satellite.state
    state.stop_word_requests.request = MagicMock(wraps=state.stop_word_requests.request)
    _wake(satellite)
    _event(satellite, "RUN_START")
    announcement = VoiceAssistantAnnounceRequest(media_id="notice")
    if reply_first:
        _event(satellite, "TTS_END", url="reply")
    else:
        satellite.pipeline.announce(announcement)
    delayed_stop = state.stop_word_requests.request.call_args.args[1]
    delayed_finish = state.tts_player.callback
    if reply_first:
        satellite.pipeline.announce(announcement)
    else:
        _event(satellite, "TTS_END", url="reply")
    _event(satellite, "RUN_END")
    _reset(satellite)
    delayed_stop()
    delayed_finish()
    assert state.tts_player.stop_calls == 0
    assert state.stop_word_requests.active
    state.stop_word_requests.handle_detection()
    assert state.tts_player.stop_calls == 1
    assert not state.stop_word_requests.active
    assert not satellite.pipeline.announcing
    assert not satellite.pipeline.active
    assert [type(msg).__name__ for msg in _sent(satellite)] == ["VoiceAssistantAnnounceFinished"]


def test_spoken_stop_after_announcement_finished_while_thinking(tmp_path):
    satellite = _satellite(tmp_path, interrupt_on_wake_word=True, listen_during_wake_sound=True)
    _wake(satellite)
    _event(satellite, "RUN_START")
    _event(satellite, "INTENT_START")
    satellite.pipeline.announce(VoiceAssistantAnnounceRequest(media_id="notice"))
    satellite.state.tts_player.finish()
    _event(satellite, "TTS_END", url="reply")
    _event(satellite, "RUN_END")
    assert satellite.pipeline.active
    _reset(satellite)
    satellite.state.stop_word_requests.handle_detection()
    assert satellite.state.tts_player.stop_calls == 1
    assert not satellite.pipeline.active
    assert not satellite.state.stop_word_requests.active
    assert satellite.pipeline._emit.call_args_list == [call(LVAEvent.TTS_FINISHED), call(LVAEvent.IDLE)]
