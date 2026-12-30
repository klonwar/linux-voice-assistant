"""Opt-in P376 reply-only detector for the BY Y02 trial."""

import ctypes
import logging
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pymicro_wakeword import MicroWakeWord

_LOGGER = logging.getLogger(__name__)
NABU = "Internal - MWW - Okay Nabu"


def decide(history: np.ndarray) -> int:
    """Return silence, Nabu or Stop from the last thirteen 64 ms blocks."""
    wake, stop, near, first, second, _, _ = history[-1]
    recent = history[-5:]
    w, _, n, x, y, f, h = recent.max(axis=0)
    steady = recent[:, 2].min() > 0.97
    voice = np.count_nonzero(history[-12:, 2] > 0.7)
    short = steady and stop > 0.05 and x < 0.5 and y < 0.1 and 3 <= voice <= 7 and history[:5, 2].max() < 0.25 and h > 0.2
    pair = steady and stop > 0.003 and f > 0.9 and h > 0.8 and x < 0.15 and y < 0.01 and w < 0.01
    if short or pair or (stop > 0.5 and near > 0.35) or (stop > 0.25 and near > 0.97):
        return 2
    early, late = history[-9:, 3:5].max(axis=0)
    sustained = voice >= 7 and near > 0.2 and ((early > 0.8 and wake > 0.03) or (first > 0.85 and second > 0.7) or (wake > 0.12 and early > 0.75 and late > 0.005))
    baseline = (wake > 0.68 or (w > 0.02 and x > 0.7 and y > 0.1)) and near > 0.04 and (n > 0.5 or w > 0.2)
    return int(sustained or baseline)


class _Network:
    """Fixed float tensors using the TFLite bindings bundled with microWakeWord."""

    def __init__(self, lib: Any, path: Path, frames: int, outputs: int) -> None:
        self.lib = lib
        self.frames = frames
        self.result = np.empty(outputs, dtype=np.float32)
        self.model = lib.TfLiteModelCreateFromFile(os.fsencode(path))
        if not self.model:
            raise ValueError(path)
        self.interpreter = lib.TfLiteInterpreterCreate(self.model, None)
        if not self.interpreter or lib.TfLiteInterpreterAllocateTensors(self.interpreter):
            raise RuntimeError(path)
        self.source = lib.TfLiteInterpreterGetInputTensor(self.interpreter, 0)
        self.target = lib.TfLiteInterpreterGetOutputTensor(self.interpreter, 0)
        if not self.source or not self.target or lib.TfLiteTensorByteSize(self.source) != frames * 160 or lib.TfLiteTensorByteSize(self.target) != self.result.nbytes:
            raise ValueError(path)

    def run(self, features: np.ndarray) -> np.ndarray:
        """Evaluate one contiguous float32 feature window."""
        data = features[-self.frames :]
        if self.lib.TfLiteTensorCopyFromBuffer(self.source, ctypes.c_void_p(data.ctypes.data), data.nbytes) or self.lib.TfLiteInterpreterInvoke(self.interpreter):
            raise RuntimeError("P376 inference failed")
        if self.lib.TfLiteTensorCopyToBuffer(self.target, ctypes.c_void_p(self.result.ctypes.data), self.result.nbytes):
            raise RuntimeError("P376 output unavailable")
        return self.result


class ReplyDetector:
    """Keep independent model state for one confirmed spoken reply."""

    def __init__(self, root: Path) -> None:
        self.wake = MicroWakeWord.from_config(root / "okay_nabu.json")
        self.stop = MicroWakeWord.from_config(root / "stop.json")
        self.networks = [_Network(self.wake.lib, root / name, size, outputs) for name, size, outputs in (("near.tflite", 64, 1), ("first.tflite", 100, 3), ("second.tflite", 100, 3))]
        self.features = np.zeros((100, 40), np.float32)
        self.history = np.zeros((13, 7))
        self.token: Optional[object] = None
        self.failed = False

    def process(self, token: Optional[object], frames: list[np.ndarray]) -> Optional[int]:
        """Return None for native processing, including after a trial failure."""
        if token is None or self.failed:
            self.token = None
            return None
        try:
            if token is not self.token:
                self.token = token
                self.wake.reset()
                self.stop.reset()
                self.features.fill(0)
                self.history.fill(0)
                _LOGGER.info("P376 scoring confirmed reply")
            if frames:
                self.features[: -len(frames)] = self.features[len(frames) :]
                self.features[-len(frames) :] = np.asarray(frames).reshape(-1, 40)
            peaks = [max((model.process_streaming_prob(frame) or 0 for frame in frames), default=0) for model in (self.wake, self.stop)]
            near, first, second = [network.run(self.features) for network in self.networks]
            self.history[:-1] = self.history[1:]
            self.history[-1] = [*peaks, near[0], first[1], second[1], first[2], second[2]]
            return decide(self.history)
        except Exception:  # pylint: disable=broad-except
            self.failed = True
            _LOGGER.exception("P376 disabled, using native detection")
            return None


def load_trial(block_size: int) -> Optional[ReplyDetector]:
    """Load once in the trial image, never on a playback callback."""
    if block_size != 1024 or os.getenv("LVA_TRIAL_P376") != "1":
        return None
    try:
        detector = ReplyDetector(Path("/app/p376"))
        _LOGGER.info("P376 ready for Standard replies")
        return detector
    except Exception:  # pylint: disable=broad-except
        _LOGGER.exception("Cannot load P376, using native detection")
        return None
