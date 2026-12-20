import csv
import threading
import time

import numpy as np

from wifisense import pipeline
from wifisense.pipeline import _LatestFrameReader
from wifisense.serial_csi import SerialCsiLogger
from wifisense.vision import (
    ObjectPoint,
    PoseKeypoint,
    PoseSkeleton,
    SceneAnalysis,
    draw_analysis,
    draw_status,
)


class FastCamera:
    def __init__(self):
        self.index = 0

    def read(self):
        if self.index == 100:
            return False, None
        frame = np.full((8, 8, 3), self.index, dtype=np.uint8)
        self.index += 1
        return True, frame

    def release(self):
        return None


def test_camera_reader_keeps_latest_frame_instead_of_queuing_stale_frames():
    reader = _LatestFrameReader(FastCamera())
    reader.start()
    deadline = time.monotonic() + 1
    while reader.error is None and time.monotonic() < deadline:
        time.sleep(0.001)
    frame = reader.next_frame(timeout=0.1)
    reader.stop()

    assert frame is not None
    assert int(frame[1][0, 0, 0]) == 99


def test_csi_matching_chooses_nearest_sample_inside_tolerance(tmp_path):
    logger = SerialCsiLogger("COM4", tmp_path / "csi.csv")
    logger._remember_sample(950, {"amplitude_0": 1.0})
    logger._remember_sample(1_030, {"amplitude_0": 2.0})

    matched = logger.nearest_sample(1_000, tolerance_ns=40)

    assert matched == ({"amplitude_0": 2.0}, 30)
    assert logger.nearest_sample(1_000, tolerance_ns=20) is None


def test_esp_clock_is_mapped_to_host_monotonic_time_and_recalibrated_on_restart(
    tmp_path,
):
    logger = SerialCsiLogger("COM4", tmp_path / "csi.csv")

    assert logger._map_esp_timestamp(1_000, 5_000_000_000) == 5_000_000_000
    assert logger._map_esp_timestamp(1_100, 5_000_250_000) == 5_000_100_000
    assert logger._map_esp_timestamp(10, 5_100_000_000) == 5_100_000_000


def test_person_point_is_highlighted_in_camera_overlay():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    analysis = SceneAnalysis(
        wall_mask=np.zeros((64, 64), dtype=np.uint8),
        wall_fraction=0.0,
        points=[ObjectPoint("person", 32, 32, 100)],
    )

    annotated = draw_analysis(frame, analysis)

    assert annotated[32, 37].tolist() == [0, 0, 255]
    assert frame.sum() == 0


def test_pose_skeleton_is_drawn_as_keypoints_and_limbs():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    analysis = SceneAnalysis(
        wall_mask=np.zeros((64, 64), dtype=np.uint8),
        wall_fraction=0.0,
        points=[],
        skeletons=(
            PoseSkeleton(
                (
                    PoseKeypoint(11, 0.25, 0.5, 0.9),
                    PoseKeypoint(13, 0.75, 0.5, 0.9),
                )
            ),
        ),
    )

    annotated = draw_analysis(frame, analysis)

    assert annotated[32, 16].tolist() == [0, 255, 0]
    assert annotated[32, 48].tolist() == [0, 255, 0]
    assert annotated[32, 32].tolist() == [0, 255, 0]
    assert frame.sum() == 0


def test_csi_sync_status_is_burned_into_recording_frame():
    frame = np.zeros((64, 128, 3), dtype=np.uint8)

    annotated = draw_status(frame, "CSI sincronizado | dt 12.0 ms")

    assert frame.sum() == 0
    assert annotated.sum() > 0


def test_pipeline_records_camera_points_and_live_csi_sync(tmp_path, monkeypatch):
    stop_event = threading.Event()
    written_frames = []
    callback_frames = []
    csi_statuses = []

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, property_id, value):
            return True

        def release(self):
            return None

    class FakeFrameReader:
        def __init__(self, capture):
            self.read_count = 0

        def start(self):
            return None

        def next_frame(self):
            self.read_count += 1
            if self.read_count <= 2:
                timestamp_ns = 1_000_000_000 + (self.read_count - 1) * 200_000_000
                return timestamp_ns, np.zeros((64, 64, 3), dtype=np.uint8)
            stop_event.set()
            return None

        def stop(self):
            return None

    class FakeSegmenter:
        def __init__(self, model_id=None):
            return None

        def analyze(self, frame, timestamp_ms=None):
            return SceneAnalysis(
                wall_mask=np.zeros(frame.shape[:2], dtype=np.uint8),
                wall_fraction=0.0,
                points=[ObjectPoint("person", 32, 32, 100)],
                skeletons=(PoseSkeleton((PoseKeypoint(0, 0.5, 0.5, 0.9),)),),
            )

        def close(self):
            return None

    class FakeSerialLogger:
        sample_count = 1
        dropped_count = 0
        invalid_count = 0
        last_invalid_error = None
        error = None

        def __init__(self, port, output_path, baudrate):
            assert baudrate == 921600

        def start(self):
            return None

        def recent_window(self, timestamp_ns, tolerance_ns, size):
            return [], "calibrando"

        def nearest_sample(self, timestamp_ns, tolerance_ns):
            return {"amplitude_0": 1.0, "rssi": -45.0}, 5_000_000

        def stop(self):
            return None

    class FakeWriter:
        def __init__(self, path, codec, fps, size):
            self.fps = fps

        def isOpened(self):
            return True

        def write(self, frame):
            written_frames.append(frame.copy())

        def release(self):
            return None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda url: FakeCapture())
    monkeypatch.setattr(pipeline.cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(pipeline, "_LatestFrameReader", FakeFrameReader)
    monkeypatch.setattr(pipeline, "SceneSegmenter", FakeSegmenter)
    monkeypatch.setattr(pipeline, "SerialCsiLogger", FakeSerialLogger)
    monkeypatch.setattr(
        pipeline,
        "draw_status",
        lambda frame, text: csi_statuses.append(text) or draw_status(frame, text),
    )
    monkeypatch.setattr(pipeline, "synchronize_observations", lambda *args, **kwargs: 1)

    output_dir = pipeline.run_camera(
        camera_url="http://phone/video",
        output_dir=tmp_path / "capture",
        serial_port="COM4",
        show_window=False,
        stop_event=stop_event,
        on_frame=lambda frame, index, csi_count, delta_ms, prediction: (
            callback_frames.append((frame, index, csi_count, delta_ms, prediction))
        ),
    )

    assert output_dir == tmp_path / "capture"
    assert len(written_frames) == 3
    assert len(callback_frames) == 2
    assert callback_frames[0][2:] == (1, 5.0, None)
    assert csi_statuses == ["CSI sincronizado | dt 5.0 ms | calibrando"] * 2
    assert written_frames[0][32, 37].tolist() == [0, 0, 255]
    with (output_dir / "observations.csv").open(newline="", encoding="utf-8") as file:
        row = next(csv.DictReader(file))
    assert '"label":"person"' in row["points_json"]
    assert '"index":0' in row["skeletons_json"]
