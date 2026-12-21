import csv
import threading
from contextlib import closing

import cv2
import numpy as np
import pytest

from wifisense import pipeline
from wifisense.camera import _LatestFrameReader
from wifisense.pose import encode_window
from wifisense.signal_buffer import CsiReplay


class Stream:
    def __init__(self, empty=False):
        self.empty = empty
        self.closed = False
        self.thread = None

    def read(self):
        self.thread = threading.get_ident()
        return (False, None) if self.empty else (True, np.zeros((4, 4, 3), np.uint8))

    def release(self):
        assert self.thread is None or self.thread == threading.get_ident()
        self.closed = True


def test_reconnects_once_and_closes_both_in_reader_thread():
    first, second = Stream(True), Stream()
    reader = _LatestFrameReader(first)
    reader.reopen = lambda: second
    reader.start()
    try:
        assert reader.next_frame(timeout=2) is not None
        assert reader.reconnections == 1
    finally:
        reader.stop()
    assert first.closed and second.closed


def test_reconnects_are_bounded_and_interruptible(monkeypatch):
    reader = _LatestFrameReader(Stream(True))
    reader.reopen = lambda: Stream(True)
    delays = []
    monkeypatch.setattr(reader._stop, "wait", delays.append)
    reader.start()
    reader._thread.join(timeout=2)
    with pytest.raises(RuntimeError, match="interrompido"):
        reader.next_frame(0)
    reader.stop()
    assert len(delays) == 3


def samples(tmp_path):
    path = tmp_path / "signal.csv"
    path.write_text(
        "timestamp_ns,amplitude_0,amplitude_1,amplitude_2,amplitude_3\n"
        + "".join(f"{1_000_000_000 + i * 10_000_000},1,2,3,4\n" for i in range(130))
    )
    return path


def test_replay_is_causal_expires_and_advances_after_end(tmp_path):
    with closing(CsiReplay(samples(tmp_path))) as replay:
        replay.rhythm_enabled = True
        assert replay.origin == 1_000_000_000
        replay.advance(replay.origin - 1)
        assert not replay.current(replay.origin, 1)
        t = replay.origin + 1_089_000_000
        replay.advance(t)
        assert replay.sample_count == 109
        assert replay.current(t, 10_000_000).rhythm.state == "aguardando"
        assert replay.nearest_sample(t, 10_000_000)[1] == 9_000_000
        window, state = replay.recent_window(t, 10_000_000, 8)
        assert state == "estavel" and encode_window(window).shape == (8, 34)
        replay.advance(t + 5_000_000_000)
        assert replay.current(t + 5_000_000_000, 1_000_000) is None
        assert replay.sample_count == 130


def test_replay_file_pair_and_pose_only(tmp_path, monkeypatch):
    class Pose:
        def detect(self, rgb, timestamp_ms):
            return ()

        def close(self):
            pass

    monkeypatch.setattr("wifisense.vision.PoseCamera", Pose)
    monkeypatch.setattr(pipeline, "PoseCamera", Pose)
    paths = [str(tmp_path / name) for name in ("a.avi", "b.avi")]
    for path in paths:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
        assert writer.isOpened()
        for _ in range(3):
            writer.write(np.zeros((180, 320, 3), np.uint8))
        writer.release()
    out = pipeline.run_camera(
        paths[0],
        tmp_path / "result",
        reference_camera=paths[1],
        pose_only=True,
        csi_csv=samples(tmp_path),
        video_start_ns=2_000_000_000,
        rhythm=True,
        show_window=False,
    )
    with (out / "synchronized.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 3 and rows[-1]["timestamp_ns"] == "2200000000"
    for row in rows:
        assert row["csi_source"] == "csv" and row["wall_fraction"] == ""
        assert (
            row["reference_timestamp_ns"]
            == row["timestamp_ns"]
            == row["csi_timestamp_ns"]
        )
    assert rows[-1]["rhythm_state"] == "aguardando"
    assert not (out / "csi.csv").exists()


@pytest.mark.parametrize(
    "opts",
    [
        {"csi_csv": "a.csv"},
        {"video_start_ns": 100},
        {"rhythm": True},
        {"pose_only": True, "projection_box": "auto", "reference_camera": 1},
        {"pose_only": True, "model_id": "bad"},
    ],
)
def test_invalid_settings_are_rejected_before_opening_streams(opts):
    with pytest.raises(ValueError):
        pipeline.run_camera(0, **opts)


def test_replay_column_metadata_retains_rssi_and_resets_on_channel_change(tmp_path):
    path = tmp_path / "link.csv"
    path.write_text(
        "timestamp_ns,amplitude_0,amplitude_1,rssi,channel,noise_floor\n"
        + "".join(f"{i},1,2,-58,{6 if i < 108 else 11},-90\n" for i in range(109))
    )
    with closing(CsiReplay(path)) as signal:
        signal.advance(108)
        before = signal.current(107, 0)
        assert before.motion.state == "estavel"
        assert before.sample.features["rssi"] == -58
        assert signal.current(108, 0).motion.state == "calibrando"
