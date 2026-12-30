"""Bounded local diagnostics for speaker-independent wake interruption."""

import logging
import os
import queue
import stat
import struct
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..mpv_player import MpvMediaPlayer

_LOGGER = logging.getLogger(__name__)
_ROOT = Path("/tmp/lva-reply-trace")
_HEADER = struct.Struct("<4sQQQffHHH")


def start_reply_trace(block_size: int) -> Optional["ReplyTrace"]:
    """Start a best-effort writer only for the supported trial configuration."""
    if block_size != 1024 or os.getenv("LVA_TRIAL_REPLY_TRACE") != "native":
        return None
    try:
        trace = ReplyTrace()
        threading.Thread(target=trace.write, name="reply-trace", daemon=True).start()
        return trace
    except Exception:  # pylint: disable=broad-except
        _LOGGER.warning("Reply trace unavailable")
        return None


class ReplyTrace:
    """Keep immutable PCM blocks off the filesystem until the writer consumes them."""

    def __init__(self) -> None:
        self.pending: queue.Queue[tuple[int, bytes]] = queue.Queue(maxsize=64)
        self.sequence = 0
        self.reply = 0
        self.token: Optional[object] = None
        self.contiguous = False
        self.previous_processed = False
        self.timestamp = 0
        self.failed = False

    def playing(self, player: "MpvMediaPlayer", token: object) -> bool:
        """Fail closed if the playback backend cannot verify the reply."""
        try:
            return not self.failed and player.is_playing_reply(token) is True
        except Exception:  # pylint: disable=broad-except
            self.failed = True
            return False

    def begin(self, token: Optional[object]) -> None:
        """Mark every read, including skipped and out-of-scope blocks."""
        self.sequence += 1
        if token is not self.token:
            self.reply = self.sequence
            self.previous_processed = False
        self.token = token
        self.timestamp = time.time_ns() if token is not None else 0
        self.contiguous = self.previous_processed
        self.previous_processed = False

    def capture(
        self,
        raw: bytes,
        processed: bytes,
        webrtc: bool,
        peak: Optional[float],
        stop_peak: Optional[float],
        *,
        native: bool,
        stopped: bool,
        stop_active: bool,
    ) -> None:
        """Offer one record without waiting for space or altering detector state."""
        if self.failed or self.token is None or len(raw) != 2048 or len(processed) > 2368:
            return
        # A buffered 10 ms WebRTC frame may start before this reply or before a bypass.
        if self.reply == self.sequence or (webrtc and not self.contiguous):
            processed = b""
        try:
            # Preserve the LVT2 layout. Retired profile bits 1, 2 and 5 stay clear.
            flags = int(webrtc) | (native << 3) | (stopped << 4) | (stop_active << 6)
            header = _HEADER.pack(b"LVT2", self.timestamp, self.sequence, self.reply, -1 if peak is None else peak, -1 if stop_peak is None else stop_peak, flags, len(raw), len(processed))
            self.pending.put_nowait((self.reply, header + raw + processed))
            self.previous_processed = webrtc
        except queue.Full:
            pass
        except Exception:  # pylint: disable=broad-except
            self.failed = True

    def write(self) -> None:
        """Publish up to 80 records per slot, including partial replies after silence."""
        try:
            _ROOT.mkdir(mode=0o700, exist_ok=True)
            info = _ROOT.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("Unsafe trace directory")
            batch: list[bytes] = []
            reply = slot = 0
            while not self.failed:
                try:
                    current, data = self.pending.get(timeout=0.5)
                except queue.Empty:
                    current, data = 0, b""
                if batch and current != reply:
                    slot = self._publish(slot, batch)
                if data:
                    reply = current
                    batch.append(data)
                    if len(batch) == 80:
                        slot = self._publish(slot, batch)
        except Exception:  # pylint: disable=broad-except
            self.failed = True
            _LOGGER.warning("Disabling local reply trace after writer failure")

    @staticmethod
    def _publish(slot: int, batch: list[bytes]) -> int:
        staging = _ROOT / "pending"
        staging.unlink(missing_ok=True)
        with os.fdopen(os.open(staging, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
            stream.writelines(batch)
        staging.replace(_ROOT / f"{slot}.bin")
        batch.clear()
        return (slot + 1) % 8
