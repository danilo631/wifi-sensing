import csv
import json
from collections import deque

import cv2
import numpy as np
import pytest

from wifisense import pipeline
from wifisense.camera import ReferenceFrames


def test_pending_live_reference_does_not_hide_newer_frame():
    class Live:
        def __init__(self):
            self.queue = deque([(50, None), (100, None)])

        def next_frame(self, timeout):
            assert timeout == 0
            return self.queue.popleft() if self.queue else None

    frames = ReferenceFrames(Live())
    assert frames.match(0, 10) is None
    assert frames.match(100, 10) == (100, None)
    assert frames.match(100, 10) is None


@pytest.mark.parametrize(
    "offset, expected",
    [
        (100, ["", "100000000", "200000000"]),
        (-100, ["0", "100000000", ""]),
        (40, ["", "140000000", "240000000"]),
    ],
)
def test_offset_and_data_capture(tmp_path, monkeypatch, offset, expected):
    class Pose:
        def detect(self, rgb, timestamp_ms):
            return ()

        def close(self):
            pass

    monkeypatch.setattr("wifisense.vision.PoseCamera", Pose)
    monkeypatch.setattr(pipeline, "PoseCamera", Pose)
    videos = [str(tmp_path / f"local-camera-{i}.avi") for i in (1, 2)]
    for path in videos:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
        assert writer.isOpened()
        for _ in range(3):
            writer.write(np.zeros((180, 320, 3), np.uint8))
        writer.release()

    def no_encoder(*args):
        pytest.fail("A captura sem vídeo não deve abrir o codec.")

    monkeypatch.setattr(cv2, "VideoWriter", no_encoder)
    preview = []
    out = pipeline.run_camera(
        videos[0],
        tmp_path / "result",
        reference_camera=videos[1],
        reference_offset_ms=offset,
        sync_tolerance_ms=50,
        pose_only=True,
        save_video=False,
        on_frame=lambda frame, *args: preview.append(frame.shape),
        show_window=False,
    )
    with (out / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["reference_timestamp_ns"] for r in rows] == expected
    assert len(preview) == 3 and not (out / "annotated.mp4").exists()
    data = (out / "session.json").read_text()
    assert "local-camera" not in data
    info = json.loads(data)
    assert info["video_saved"] is False and info["csi"] is None
    assert info["frames_per_second"] == 10 and info["mean_latency_ms"] is None
    assert info["reference"]["missing"] == 1 and info["reference"]["matched"] == 2
    assert info["reference"]["mean_absolute_ms"] == (40 if offset == 40 else 0)
    assert info["reference"]["offset_ms"] == offset


@pytest.mark.parametrize("offset", [1, -1000, float("inf"), float("nan")])
def test_video_offset_is_rejected_for_live_sources(offset):
    with pytest.raises(ValueError, match="deslocamento"):
        pipeline.run_camera(0, reference_camera=1, reference_offset_ms=offset)


def test_session_file_never_overwritten(tmp_path):
    path = tmp_path / "session.json"
    path.write_text("existing")
    with pytest.raises(ValueError, match="nova pasta"):
        pipeline.run_camera(0, output_dir=tmp_path)
    assert path.read_text() == "existing"


def test_summary_separates_live_matches_from_final_join(tmp_path):
    from types import SimpleNamespace

    from wifisense.metrics import SessionMetrics
    from wifisense.pipeline import FrameTiming

    metrics = SessionMetrics(None, "serial")
    for t in range(2):
        metrics.update(
            t * 50_000_000,
            SimpleNamespace(skeletons=()),
            {"projection_visible": 0},
            FrameTiming(18, 20 + t * 4, 1),
            None if t == 0 else 7,
        )
    metrics.save(tmp_path, True, 2, 100)
    summary = json.loads((tmp_path / "session.json").read_text())
    assert summary["csi"]["matched"] == 1
    assert summary["csi"]["synchronized_rows"] == 2
    assert summary["csi"]["coverage_percent"] == 50
    assert summary["reference"] is None
    assert summary["mean_latency_ms"] == 22
