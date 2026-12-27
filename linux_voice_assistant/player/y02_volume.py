"""Read the BY Y02 hardware volume without changing its mixer."""

import asyncio
import logging
import re
import subprocess
from contextlib import suppress
from typing import Callable

_LOGGER = logging.getLogger(__name__)


def reply_factor(level: int) -> float:
    """Return the reply-only player multiplier for the hardware percentage."""
    if level <= 70:
        return 1.0
    for start, target, slope in ((70, 70, 0.8), (80, 78, 0.7), (90, 85, 0.5)):
        if level <= start + 10:
            return (target + (level - start) * slope) / level
    raise ValueError("Invalid Y02 volume")


def read_factor() -> float:
    """Read the louder PCM channel. The virtual echo sink has a different volume."""
    output = subprocess.check_output(["amixer", "-c", "Y02", "cget", "name=PCM Playback Volume"], timeout=0.25, stderr=subprocess.DEVNULL)
    match = re.search(rb"^\s*: values=(\d+),(\d+)\s*$", output, re.MULTILINE)
    if not match or b"min=0,max=999," not in output:
        raise ValueError("Unexpected Y02 PCM control")
    raw = max(int(match[1]), int(match[2]))
    if raw > 999:
        raise ValueError("Unexpected Y02 PCM level")
    return reply_factor(round(raw * 100 / 999))


async def follow_volume(update: Callable[[float], None]) -> None:
    """Follow physical key changes off the audio and event-loop threads."""
    failed = False
    while True:
        try:
            proc = await asyncio.create_subprocess_exec("stdbuf", "-oL", "amixer", "-c", "Y02", "events", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            try:
                assert proc.stdout is not None
                update(await asyncio.to_thread(read_factor))
                failed = False
                while True:
                    try:
                        line = await asyncio.wait_for(proc.stdout.readline(), timeout=60)
                    except asyncio.TimeoutError:
                        # Reconcile a missed event without polling the idle mixer continuously.
                        line = b"PCM Playback Volume"
                    if not line:
                        raise OSError("Y02 mixer disconnected")
                    if b"PCM Playback Volume" in line:
                        update(await asyncio.to_thread(read_factor))
            finally:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                await proc.wait()
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            if not failed:
                _LOGGER.warning("Y02 volume unavailable, using normal reply volume: %s", err)
            failed = True
            update(1.0)
            await asyncio.sleep(5)
