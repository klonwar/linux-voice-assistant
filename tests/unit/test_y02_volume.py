"""BY Y02 reply curve and read-only ALSA event handling."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

from linux_voice_assistant.player import y02_volume as y02


@pytest.mark.parametrize(("level", "expected"), [(0, 0), (60, 60), (70, 70), (75, 74), (80, 78), (85, 81.5), (90, 85), (95, 87.5), (100, 90)])
def test_curve(level, expected):
    assert level * y02.reply_factor(level) == pytest.approx(expected)


def test_every_step_increases():
    levels = [v * y02.reply_factor(v) for v in range(101)]
    assert all(a < b for a, b in zip(levels, levels[1:]))


def test_read_pcm():
    with patch.object(y02.subprocess, "check_output", return_value=b"; min=0,max=999,step=0\n  : values=799,999\n") as read:
        assert y02.read_factor() == 0.9
        assert read.call_args.args[0] == ["amixer", "-c", "Y02", "cget", "name=PCM Playback Volume"]
        read.return_value = b"min=0,max=100,step=0\n  : values=99,99\n"
        with pytest.raises(ValueError):
            y02.read_factor()


@pytest.mark.asyncio
async def test_mixer_events_and_disconnect():
    process = Mock(returncode=None)
    process.stdout.readline = AsyncMock(side_effect=[b"Mic Capture Volume", b"event value: PCM Playback Volume", b""])
    process.wait = AsyncMock()
    replacement = Mock(returncode=None)
    replacement.stdout.readline = AsyncMock(side_effect=asyncio.CancelledError)
    replacement.wait = AsyncMock()
    factors = []
    with (
        patch.object(y02.asyncio, "create_subprocess_exec", side_effect=[process, replacement]),
        patch.object(y02, "read_factor", side_effect=[1.0, 0.9, 0.95]),
        patch.object(y02.asyncio, "sleep", return_value=None),
        pytest.raises(asyncio.CancelledError),
    ):
        await y02.follow_volume(factors.append)
    assert factors == [1.0, 0.9, 1.0, 0.95]
    replacement.kill.assert_called_once()
    replacement.wait.assert_awaited_once()
    process.kill.assert_called_once()
    process.wait.assert_awaited_once()
