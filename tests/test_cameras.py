import numpy as np
import pytest

from wifisense.camera import ReferenceFrames, VideoReader, camera_source
from wifisense.pipeline import run_camera


@pytest.mark.parametrize(
    "source,expected",
    [
        (" 0 ", 0),
        (1, 1),
        ("/dev/video2", "/dev/video2"),
        ("rtsp://cam/live", "rtsp://cam/live"),
        ("http://phone/video", "http://phone/video"),
    ],
)
def test_sources(source, expected):
    assert camera_source(source) == expected


def test_invalid_combinations(tmp_path):
    with pytest.raises(ValueError):
        camera_source("rtsp://")
    with pytest.raises(ValueError, match="diferentes"):
        run_camera(0, reference_camera="0")
    with pytest.raises(ValueError, match="ESP32"):
        run_camera(0, pose_session="train-person")
    video = tmp_path / "sample.mp4"
    video.touch()
    with pytest.raises(ValueError, match="ao vivo"):
        run_camera(str(video), serial_port="COM1")
    with pytest.raises(ValueError, match="referência"):
        run_camera("0", projection_box="0,0,1,1")


def test_file_pairing_drops_old_and_never_repeats():
    class Capture:
        index = 0

        def get(self, key):
            return 10

        def read(self):
            self.index += 1
            return self.index <= 4, np.zeros((8, 8, 3))

    frames = ReferenceFrames(VideoReader(Capture()))
    assert frames.match(0, 10)[0] == 0
    assert frames.match(20_000_000, 10) is None
    assert frames.match(100_000_000, 10)[0] == 100_000_000
    assert frames.match(290_000_000, 20_000_000)[0] == 300_000_000
    assert frames.match(300_000_000, 10) is None
