import math

import numpy as np
import pytest

from wifisense.csi import CsiSample
from wifisense.motion import Reading
from wifisense.rhythm import RhythmDetector


def simulate(detector, rate, noise=0.015, active=8):
    rng = np.random.default_rng(21)
    for i in range(350):
        t = i * 0.1 + rng.uniform(0, 0.015)
        wave = math.sin(2 * math.pi * t * rate / 60)
        values = 20 + rng.normal(0, noise, 8)
        values[:active] += np.resize([1, -1], active) * wave
        if i % 93 == 0:
            values[1] += 7
        sample = CsiSample(
            round(t * 1e9), {f"amplitude_{k}": v for k, v in enumerate(values)}
        )
        result = detector.update(sample, Reading(sample.timestamp_ns, "estavel"))
    return result


@pytest.mark.parametrize("rate", [8, 14, 24, 30])
def test_periodicity_tolerates_jitter_and_spikes(rate):
    result = simulate(RhythmDetector(), rate)
    assert result.state == "periodico"
    assert result.cycles_per_min == rate
    assert result.concentration > 0.6
    assert result.carriers >= 3


@pytest.mark.parametrize(
    "rate,noise,active", [(0, 0, 8), (0, 1, 8), (54, 0.01, 8), (14, 0.01, 2)]
)
def test_rejects_insufficient_or_out_of_band_signals(rate, noise, active):
    result = simulate(RhythmDetector(), rate, noise, active)
    assert result.state == "sem_pico"
    assert result.cycles_per_min is None


def test_movement_and_gaps_clear_history():
    detector = RhythmDetector()
    assert simulate(detector, 18).cycles_per_min == 18
    sample = CsiSample(40_000_000_000, {f"amplitude_{k}": 3 for k in range(8)})
    assert (
        detector.update(sample, Reading(sample.timestamp_ns, "estavel")).state
        == "aguardando"
    )
    assert len(detector.history) == 1
    result = detector.update(sample, Reading(sample.timestamp_ns, "movimento"))
    assert result.cycles_per_min is None and not detector.history
