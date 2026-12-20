"""Experimental motion estimates from consecutive CSI amplitude profiles."""

import math
from collections import deque
from dataclasses import dataclass
from statistics import median

from .csi import CsiSample


@dataclass(frozen=True)
class Reading:
    timestamp_ns: int
    state: str
    score: float | None = None
    threshold: float | None = None


class MotionDetector:
    def __init__(self, calibration: int = 100):
        if calibration < 10:
            raise ValueError("Use pelo menos 10 diferenças para calibrar.")
        self.calibration = calibration
        self._reset()

    def _reset(self) -> None:
        self.previous = None
        self.baseline = []
        self.window = deque(maxlen=5)
        self.threshold = None
        self.moving = False

    def update(self, sample: CsiSample) -> Reading:
        t = sample.timestamp_ns
        features = sample.features
        amplitudes = {k: v for k, v in features.items() if k.startswith("amplitude_")}
        if len(amplitudes) < 2:
            raise ValueError("A captura precisa conter pelo menos duas amplitudes CSI.")
        norm = math.hypot(*amplitudes.values())
        if not math.isfinite(norm) or not norm or min(amplitudes.values()) < 0:
            self._reset()
            return Reading(t, "sem_sinal")

        profile = {k: v / norm for k, v in amplitudes.items()}
        channel = features.get("channel")
        if self.previous is not None:
            last_t, last_channel, last = self.previous
            if (
                not 0 <= t - last_t <= 1_000_000_000
                or channel != last_channel
                or profile.keys() != last.keys()
            ):
                self._reset()

        previous = self.previous
        self.previous = t, channel, profile
        if previous is None:
            return Reading(t, "calibrando")

        distance = math.sqrt(sum((profile[k] - previous[2][k]) ** 2 for k in profile))
        if self.threshold is None:
            self.baseline.append(distance)
            if len(self.baseline) == self.calibration:
                center = median(self.baseline)
                mad = median(abs(x - center) for x in self.baseline)
                self.threshold = center + max(0.03, 6 * mad)
            return Reading(t, "calibrando", threshold=self.threshold)

        self.window.append(distance)
        if len(self.window) < self.window.maxlen:
            return Reading(t, "calibrando", threshold=self.threshold)
        score = median(self.window)
        # Hysteresis avoids flipping states close to the noise threshold.
        self.moving = score > self.threshold * (0.75 if self.moving else 1)
        state = "movimento" if self.moving else "estavel"
        return Reading(t, state, score, self.threshold)
