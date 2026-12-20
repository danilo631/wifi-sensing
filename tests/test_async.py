import asyncio
import csv
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from wifisense import pipeline, recording
from wifisense.camera import ReferenceFrames
from wifisense.recording import Recorder
from wifisense.serial_csi import serial_lines
from wifisense.vision import ObjectPoint, SceneAnalysis, SceneSegmenter


def test_cancel_waits_for_capture_cleanup(monkeypatch, tmp_path):
    entered = threading.Event()
    finished = threading.Event()

    def capture(camera, *, stop_event, show_window):
        assert camera == 0 and not show_window
        entered.set()
        assert stop_event.wait(3)
        finished.set()
        return tmp_path

    monkeypatch.setattr(pipeline, "run_camera", capture)

    async def run():
        task = asyncio.create_task(pipeline.run_camera_async(0))
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()

    asyncio.run(run())


def test_live_reference_does_not_block():
    class Reader:
        def next_frame(self, timeout):
            assert timeout == 0

    assert ReferenceFrames(Reader()).match(100, 20) is None


def test_chunked_serial_across_timeouts_and_bad_lines():
    class Port:
        chunks = iter([b"CSI,", b"", b"1\nCSI,2\n", b"x" * 8192, b"x", b"bad\nCSI,3\n"])
        in_waiting = 8192

        def read(self, n):
            return next(self.chunks)

    lines = serial_lines(Port())
    assert [next(lines) for _ in range(8)] == [
        b"",
        b"",
        b"CSI,1",
        b"CSI,2",
        b"",
        b"",
        b"",
        b"CSI,3",
    ]


def test_fast_vision_expires_background_without_reusing_pose():
    segmenter = object.__new__(SceneSegmenter)
    segmenter._latest = segmenter._submitted_ms = segmenter._pending = None
    segmenter.pose = SimpleNamespace(detect=lambda rgb, t: (t,))
    segmenter._segment = lambda rgb: (
        np.ones((12, 16), np.uint8),
        1.0,
        [ObjectPoint("person", 3, 4, 8)],
    )
    image = np.zeros((12, 16, 3), np.uint8)
    with ThreadPoolExecutor(1) as segmenter.worker:
        first = segmenter._fast_analysis(image, 0)
        first.segmentation_job.result(timeout=1)
        second = segmenter._fast_analysis(image, 60)
        assert second.segmentation_age_ms == 60 and second.segmentation_job is None
        assert second.skeletons == (60,) and not second.points
        assert second.wall_mask.all()
        # A slow inference may not start another job, even after expiration.
        segmenter._pending = Future()
        late = segmenter._fast_analysis(image, 400)
        assert late.segmentation_age_ms is None and not late.wall_mask.any()
        assert late.skeletons == (400,) and late.segmentation_job is None


class Writer:
    def __init__(self):
        self.frames = []
        self.closed = False

    def isOpened(self):
        return True

    def write(self, image):
        self.frames.append(int(image[0, 0, 0]))

    def release(self):
        self.closed = True


def test_recorder_orders_frames_and_uses_only_exact_scene_labels(tmp_path, monkeypatch):
    writer = Writer()
    monkeypatch.setattr(recording.cv2, "VideoWriter", lambda *a: writer)
    mask = np.zeros((8, 8), np.uint8)
    old = ObjectPoint("old", 2, 2, 1)
    job = Future()
    with Recorder(tmp_path, 10, "run") as rec:
        for i in range(3):
            result = SceneAnalysis(mask, 0.9, [old], (), 100, job if i == 0 else None)
            rec.submit(np.full((8, 8, 3), i, np.uint8), i * 200_000_000, i, result, {})
        assert len(rec.pending) == 3
        job.set_result((mask, 0.1, [ObjectPoint("new", 1, 1, 1)]))
    assert writer.closed and writer.frames == [0, 0, 1, 1, 2]
    with (tmp_path / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert "new" in rows[0]["points_json"] and float(rows[0]["wall_fraction"]) == 0.1
    assert rows[1]["wall_fraction"] == "" and rows[1]["points_json"] == "[]"
    assert rows[1]["segmentation_age_ms"] == "100"


def test_recorder_reports_worker_error_and_releases_video(tmp_path, monkeypatch):
    writer = Writer()
    writer.isOpened = lambda: False
    monkeypatch.setattr(recording.cv2, "VideoWriter", lambda *a: writer)
    with (
        pytest.raises(RuntimeError, match="annotated.mp4"),
        Recorder(tmp_path, 10, "run") as rec,
    ):
        rec.submit(np.zeros((8, 8, 3), np.uint8), 0, 0, None, {})
    assert writer.closed and rec.file.closed
