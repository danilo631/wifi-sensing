import pytest

from wifisense.csi import CsiSample
from wifisense.motion import MotionDetector


def packet(i, a=1, b=2, channel=6):
    return CsiSample(i * 10_000_000, {
        "amplitude_0": a, "amplitude_1": b, "channel": channel, "rssi": -i
    })


def calibrated():
    detector = MotionDetector(10)
    for i in range(15):
        assert detector.update(packet(i)).state == "calibrando"
    assert detector.update(packet(15)).state == "estavel"
    return detector


def test_gain_spike_motion_and_recovery():
    detector = calibrated()
    assert detector.update(packet(16, 10, 20)).state == "estavel"
    detector.update(packet(17, 2, 1))
    assert detector.update(packet(18)).state == "estavel"
    for i in range(19, 25):
        result = detector.update(packet(i, 1 + i % 2, 2 - i % 2))
    assert result.state == "movimento"
    for i in range(25, 31):
        result = detector.update(packet(i))
    assert result.state == "estavel"


@pytest.mark.parametrize("sample", [
    packet(120), packet(2), packet(16, channel=11),
    CsiSample(160_000_000, {"amplitude_0": 1, "channel": 6}),
])
def test_discontinuity_restarts_calibration(sample):
    assert calibrated().update(sample).state == "calibrando"


def test_invalid_signal():
    detector = calibrated()
    assert detector.update(packet(16, 0, 0)).state == "sem_sinal"
    assert detector.update(packet(17)).state == "calibrando"
    with pytest.raises(ValueError, match="amplitudes"):
        detector.update(CsiSample(1, {"rssi": -50}))
