"""Spoken Stop ends a question in interruptible Standard mode."""

from pathlib import Path

import pytest

from .audio import TTS_TONE_HZ, play_into_mic
from .conftest import LVA_START_TIMEOUT, _free_port
from .lva import LvaProcess

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(name="lva")
def interruptible_satellite(tmp_path, virtual_audio):  # pylint: disable=unused-argument
    """Use the shared HA fixture with a dedicated interruptible satellite."""
    process = LvaProcess(_free_port(), _free_port(), tmp_path, extra_args=["--interrupt-on-wake-word"])
    process.start()
    try:
        assert process.wait_for_log("Server started", LVA_START_TIMEOUT), process.full_log()
        yield process
    finally:
        process.stop()


async def test_spoken_stop_cancels_follow_up(lva, ha, media_server, speaker):
    """Stop cuts off the question without listening again until a fresh wake word."""
    await play_into_mic(FIXTURES / "okay_nabu.wav")
    await ha.wait_for_start(1, timeout=10)
    mark = speaker.mark()
    ha.run_pipeline("timer", "For how long?", f"{media_server.base_url}/tts_marker_long.wav", continue_conversation=True)
    assert await speaker.wait_for_tone(mark, TTS_TONE_HZ, timeout=5)
    log = lva.log_mark()
    await play_into_mic(FIXTURES / "stop.wav")
    await lva.wait_for_log_line("Stop word detected", log, timeout=8)
    await lva.wait_for_log_line("TTS response finished", log)
    assert not await speaker.wait_for_tone(speaker.mark(), TTS_TONE_HZ, timeout=2)
    assert len(ha.starts) == 1
    await play_into_mic(FIXTURES / "okay_nabu.wav")
    await ha.wait_for_start(2, timeout=10)
    ha.run_pipeline("done", None, None)
