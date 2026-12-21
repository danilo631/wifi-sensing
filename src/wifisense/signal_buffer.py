"""Shared bounded CSI history for camera sessions, on a single time base."""

import threading
from collections import deque
from dataclasses import dataclass

from .csi import CsiSample, iter_csi_samples
from .motion import MotionDetector, Reading
from .rhythm import Rhythm, RhythmDetector


@dataclass(frozen=True)
class Signal:
    sample: CsiSample
    motion: Reading
    rhythm: Rhythm | None


class SignalBuffer:
    def __init__(self):
        self._samples_lock = threading.Lock()
        self._recent_samples: deque[Signal] = deque(maxlen=256)
        self._motion = MotionDetector()
        self.rhythm_enabled = False
        self._rhythm = RhythmDetector()
        self.sample_count = 0

    def _reset_signal(self):
        self._motion = MotionDetector()
        self._rhythm = RhythmDetector()
        with self._samples_lock:
            self._recent_samples.clear()

    def _remember_sample(self, timestamp_ns: int, features: dict[str, float]):
        sample = CsiSample(timestamp_ns, features)
        motion = (
            self._motion.update(sample)
            if "amplitude_0" in features and "amplitude_1" in features
            else Reading(timestamp_ns, "sem_sinal")
        )
        rhythm = self._rhythm.update(sample, motion) if self.rhythm_enabled else None
        with self._samples_lock:
            self._recent_samples.append(Signal(sample, motion, rhythm))

    def nearest_sample(self, timestamp_ns: int, tolerance_ns: int):
        if tolerance_ns < 0:
            raise ValueError("A tolerância de CSI não pode ser negativa.")
        with self._samples_lock:
            samples = tuple(self._recent_samples)
        if not samples:
            return None
        sample = min(
            samples, key=lambda s: abs(s.sample.timestamp_ns - timestamp_ns)
        ).sample
        delta_ns = abs(sample.timestamp_ns - timestamp_ns)
        return (sample.features, delta_ns) if delta_ns <= tolerance_ns else None

    def current(self, timestamp_ns, tolerance_ns):
        with self._samples_lock:
            for data in reversed(self._recent_samples):
                age = timestamp_ns - data.sample.timestamp_ns
                if age >= 0:
                    return data if age <= tolerance_ns else None
        return None

    def recent_window(self, timestamp_ns, tolerance_ns, size):
        """Only packets already captured at frame time can supervise a pose."""
        window = []
        motion = None
        with self._samples_lock:
            for data in reversed(self._recent_samples):
                t = data.sample.timestamp_ns
                if t > timestamp_ns:
                    continue
                if not window:
                    if timestamp_ns - t > tolerance_ns:
                        break
                    motion = data.motion.state
                window.append((t, data.sample.features))
                if len(window) == size:
                    break
        return window[::-1], motion


class CsiReplay(SignalBuffer):
    """Advance with the video, never buffering the entire recording."""

    def __init__(self, path, video_start_ns=None):
        super().__init__()
        self._stream = iter_csi_samples(path)
        self._next = next(self._stream, None)
        if self._next is None:
            raise ValueError("O CSV CSI não contém amostras.")
        self.origin = (
            self._next.timestamp_ns if video_start_ns is None else video_start_ns
        )

    def advance(self, timestamp_ns):
        while self._next is not None and self._next.timestamp_ns <= timestamp_ns:
            sample = self._next
            self._remember_sample(sample.timestamp_ns, sample.features)
            self.sample_count += 1
            self._next = next(self._stream, None)

    def close(self):
        self._stream.close()
