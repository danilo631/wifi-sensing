import pytest

from wifisense.csi import CsiSample
from wifisense.motion import MotionDetector


def packet(i, a=1, b=2, channel=6):
    return CsiSample(
        i * 10_000_000,
        {"amplitude_0": a, "amplitude_1": b, "channel": channel, "rssi": -i},
    )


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


@pytest.mark.parametrize(
    "sample",
    [
        packet(120),
        packet(2),
        packet(16, channel=11),
        CsiSample(160_000_000, {"amplitude_0": 1, "amplitude_2": 2, "channel": 6}),
    ],
)
def test_discontinuity_restarts_calibration(sample):
    assert calibrated().update(sample).state == "calibrando"


def test_invalid_signal():
    detector = calibrated()
    assert detector.update(packet(16, 0, 0)).state == "sem_sinal"
    assert detector.update(packet(17)).state == "calibrando"
    with pytest.raises(ValueError, match="amplitudes"):
        detector.update(CsiSample(1, {"rssi": -50}))


def test_replay(tmp_path, capsys):
    import json
    from wifisense.monitor import main

    path = tmp_path / "csi.csv"
    path.write_text(
        "timestamp_ns,amplitude_0,amplitude_1\n"
        + "".join(f"{i},1,2\n" for i in range(20))
    )
    main(["--csv", str(path), "--calibration", "10", "--changes"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["state"] for row in rows] == ["calibrando", "estavel"]
    assert rows[-1]["score"] == 0
    with pytest.raises(SystemExit) as error:
        main(["--csv", str(path)])
    assert error.value.code == 2


def test_live_serial(monkeypatch, capsys):
    from wifisense import monitor

    class Port:
        lines = iter(
            [
                b"boot",
                b"CSI_DROP,2",
                b"CSI,bad",
                b"CSI2,100,-40,6,-90,8,1,0,0,0,0,3,4,6,8",
            ]
        )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def readline(self):
            return next(self.lines)

    port = Port()
    monkeypatch.setattr(monitor.serial, "Serial", lambda *a, **kw: port)
    samples = monitor.live_samples("COM1", 921600)
    assert next(samples) == CsiSample(
        100000, {"amplitude_0": 5, "amplitude_1": 10, "channel": 6}
    )
    samples.close()
    assert port.closed
    assert "CSI_DROP,2" in capsys.readouterr().err
