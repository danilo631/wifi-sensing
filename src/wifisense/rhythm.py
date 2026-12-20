"""Estimate slow periodic changes of a stationary CSI link, not vital signs."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .csi import CsiSample
from .motion import Reading


@dataclass(frozen=True)
class Rhythm:
    state: str
    cycles_per_min: float | None = None
    concentration: float | None = None
    carriers: int = 0


def _spectrum(grid):
    # Hampel filter, independently per subcarrier. Limit the effect of spikes
    # before scoring periodicity across the entire window.
    padded = np.pad(grid, ((4, 4), (0, 0)), mode="reflect")
    neighborhoods = np.lib.stride_tricks.sliding_window_view(padded, 9, axis=0)
    center = np.median(neighborhoods, axis=2)
    mad = np.median(abs(neighborhoods - center[:, :, None]), axis=2)
    clean = np.where(abs(grid - center) > np.maximum(4.45 * mad, 0.001), center, grid)
    t = np.linspace(-1, 1, len(grid))[:, None]
    residual = clean - clean.mean(axis=0)
    residual -= t * (residual * t).sum(axis=0) / (t * t).sum()
    usable = residual.std(axis=0) >= 0.003
    if usable.sum() < 3:
        return Rhythm("sem_pico")

    power = (
        abs(np.fft.rfft(residual[:, usable] * np.hanning(len(grid))[:, None], axis=0))
        ** 2
    )
    power[0] = 0
    totals = power.sum(axis=0)
    peaks = power.argmax(axis=0)
    # With 30 s per window, bins 3..15 represent 6..30 cycles/min.
    candidate = int(power[3:16].sum(axis=1).argmax()) + 3
    strength = power[candidate - 1 : candidate + 2].sum(axis=0) / np.maximum(
        totals, 1e-12
    )
    agree = (
        (peaks >= 3)
        & (peaks <= 15)
        & (abs(peaks - candidate) <= 1)
        & (strength >= 0.60)
    )
    votes = int(agree.sum())
    if votes < 3 or votes * 2 <= len(peaks):
        return Rhythm("sem_pico")
    return Rhythm(
        "periodico", 2.0 * candidate, round(float(np.median(strength[agree])), 3), votes
    )


class RhythmDetector:
    """Bound memory and recompute the spectrum at most every two seconds."""

    def __init__(self):
        self.history = deque(maxlen=604)
        self.keys = None
        self.last_run = None
        self.result = Rhythm("aguardando")

    def _reset(self, state):
        self.history.clear()
        self.last_run = None
        self.result = Rhythm(state)
        return self.result

    def update(self, sample: CsiSample, motion: Reading) -> Rhythm:
        if motion.state != "estavel":
            return self._reset(motion.state)
        t = sample.timestamp_ns
        if self.history:
            gap = t - self.history[-1][0]
            if not 0 < gap <= 400_000_000:
                self._reset("aguardando")
            elif gap < 50_000_000:
                return self.result
        keys = tuple(k for k in sample.features if k.startswith("amplitude_"))[:128]
        if len(keys) < 4:
            return self._reset("poucas_subportadoras")
        if keys != self.keys:
            self._reset("aguardando")
            self.keys = keys
        values = np.asarray([sample.features[k] for k in keys], dtype=float)
        gain = np.sqrt(np.mean(values**2))
        if not np.isfinite(gain) or gain <= 0:
            return self._reset("sem_sinal")
        self.history.append((t, values / gain))
        if t - self.history[0][0] < 30_000_000_000:
            self.result = Rhythm("aguardando")
        elif self.last_run is None or t - self.last_run >= 2_000_000_000:
            self.last_run = t
            times, profiles = zip(*self.history)
            seconds = (np.array(times, dtype=np.int64) - t) / 1e9
            # Resample irregular arrival times to exactly 300 samples at 10 Hz.
            uniform = np.arange(-299, 1) / 10
            grid = np.column_stack(
                [np.interp(uniform, seconds, column) for column in np.array(profiles).T]
            )
            self.result = _spectrum(grid)
        return self.result
