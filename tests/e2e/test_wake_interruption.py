"""Wake interruption over ESPHome with real wake models and virtual audio."""

import asyncio
from pathlib import Path

import pytest
from aioesphomeapi import VoiceAssistantEventType

from .audio import TTS_TONE_HZ, play_into_mic
from .conftest import LVA_START_TIMEOUT, SETTLE_SECONDS, _free_port
from .fake_ha import FakeHomeAssistant
from .lva import LvaProcess

WAKE = Path(__file__).parent / "fixtures" / "okay_nabu.wav"


@pytest.mark.parametrize("phase", ["recording", "thinking", "reply"])
async def test_interrupt_standard(tmp_path, media_server, speaker, phase):
    """A second wake replaces a Standard run once, cuts off speech and leaves the next wake usable."""
    process = LvaProcess(_free_port(), _free_port(), tmp_path, extra_args=["--interrupt-on-wake-word", "--listen-during-wake-sound", "--refractory-seconds", "0"])
    ha = FakeHomeAssistant()
    process.start()
    try:
        assert process.wait_for_log("Server started", LVA_START_TIMEOUT), process.full_log()
        await ha.connect(process.api_port)
        await asyncio.sleep(SETTLE_SECONDS)
        await play_into_mic(WAKE)
        await ha.wait_for_start(1, timeout=10)
        url = f"{media_server.base_url}/tts_marker_long.wav"
        if phase == "thinking":
            ha.stop_streaming()
            ha.client.send_voice_assistant_event(VoiceAssistantEventType.VOICE_ASSISTANT_INTENT_START, None)
        elif phase == "reply":
            mark = speaker.mark()
            ha.run_pipeline("story", "Rome", url, continue_conversation=True)
            assert await speaker.wait_for_tone(mark, TTS_TONE_HZ, timeout=5)

        await asyncio.sleep(0.6)
        assert len(ha.starts) == 1
        await play_into_mic(WAKE)
        await ha.wait_for_start(2, timeout=10)
        assert ha.stops == (0 if phase == "reply" else 1)
        mark = process.log_mark()
        ha.run_pipeline("lights", None, None)
        await process.wait_for_log_line("Playing pipeline ended sound", mark)
        await asyncio.sleep(0.5)
        assert not await speaker.wait_for_tone(speaker.mark(), TTS_TONE_HZ, timeout=1.5)
        assert len(ha.starts) == 2
        await play_into_mic(WAKE)
        await ha.wait_for_start(3, timeout=10)
        ha.run_pipeline("done", None, None)
    finally:
        await ha.disconnect()
        process.stop()
