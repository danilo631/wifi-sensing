import json
from io import BytesIO

import pytest

from wifisense import monitor
from wifisense.csi import CsiSample, iter_csi_samples
from wifisense.motion import Reading
from wifisense.report import Session
from wifisense.serial_csi import SerialCsiLogger


def test_serial_restart_recording(monkeypatch, tmp_path):
    stream = BytesIO(b"CSI,100,-50,4,0,0,5,0,8\nCSI,1,-51,4,0,0,8,0,5\n")
    monkeypatch.setattr(monitor.serial, "Serial", lambda *a, **kw: stream)
    path = tmp_path / "raw.csv"
    with path.open("w", newline="") as file:
        live = monitor.live_samples("COM2", 921600, file)
        first, second = next(live), next(live)
        live.close()
    a, b = iter_csi_samples(path)
    assert first.timestamp_ns == a.timestamp_ns
    assert second.timestamp_ns == b.timestamp_ns > a.timestamp_ns + 10**9
    assert b.features["amplitude_0"] == 8
    assert b.features["rssi"] == -51


def test_bad_drop_does_not_stop_capture(tmp_path):
    logger = SerialCsiLogger("COM1", tmp_path / "capture.csv")

    class Stream(BytesIO):
        def readline(self):
            result = super().readline()
            if not result:
                logger._stop.set()
            return result

    logger._serial = Stream(
        b"CSI_DROP,-1\nCSI_DROP,x\nCSI_DROP,3\nCSI,1,-40,4,0,1,2,3,4\n"
    )
    logger._read_loop()
    assert logger.error is None
    assert (logger.invalid_count, logger.dropped_count, logger.sample_count) == (
        2,
        3,
        1,
    )


def test_bounded_report(tmp_path):
    session = Session()
    for i in range(9000):
        t = i * 1000000 + (2000000000 if i >= 5000 else 0)
        sample = CsiSample(t, {"amplitude_0": 2, "amplitude_1": 3})
        session.add(sample, Reading(t, "movimento" if i % 2 else "estavel"))
    path = tmp_path / "session.html"
    session.write(path)
    data = json.JSONDecoder().raw_decode(
        path.read_text(encoding="utf8").split("const data=")[1]
    )[0]
    assert data["count"] == 9000
    assert data["events"] == 4500
    assert data["gaps"] == 1
    assert len(data["rows"]) == 2250
    with pytest.raises(FileExistsError):
        session.write(path)
