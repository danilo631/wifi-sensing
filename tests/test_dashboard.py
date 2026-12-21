import numpy as np
import pytest

from wifisense.dashboard import COLUMNS, STEP, SignalHistory
from wifisense.display import Display, View
from wifisense.drawing import INK
from wifisense.fusion import Projection
from wifisense.signal_buffer import SignalBuffer
from wifisense.vision import SceneAnalysis


def sample(t, channel=1, gain=1):
    source = SignalBuffer()
    source._remember_sample(
        t, {"amplitude_0": 2 * gain, "amplitude_1": gain, "channel": channel}
    )
    return source.current(t, 0)


def test_waterfall_uses_sample_clock_keeps_gaps_and_expires_old_packets():
    history = SignalHistory()
    history.add(sample(0))
    history.add(sample(1))
    history.add(sample(2 * STEP, gain=2))
    colored = history.pixels(2 * STEP)
    assert len(history.samples) == 2
    assert (colored[:, -2] == INK).all()
    assert (colored[:, -1] == colored[:, -3]).all()
    assert not (colored[:, -1] == INK).all()
    assert (history.pixels((COLUMNS + 2) * STEP) == INK).all()


def test_waterfall_resets_after_channel_change_or_clock_reset():
    history = SignalHistory()
    for i in range(COLUMNS + 10):
        history.add(sample(i * STEP))
    assert len(history.samples) == COLUMNS
    history.add(sample((COLUMNS + 11) * STEP, 6))
    assert len(history.samples) == 1
    history.add(sample(0, 6))
    assert len(history.samples) == 1 and history.samples[0][0] == 0


@pytest.mark.parametrize("size", [(640, 480), (480, 854), (1280, 720), (160, 90)])
def test_dashboard_keeps_frame_dimensions_and_raw_data(size):
    w, h = size
    frame = np.zeros((h, w, 3), np.uint8)
    projection = Projection("", (), None, None, None, None, {})
    display = Display()
    analysis = SceneAnalysis(np.zeros((h, w), np.uint8), 0.0, [])
    for i, signal in enumerate([None, sample(STEP), None]):
        out = display.render(
            frame, i * STEP, analysis, projection, View("dashboard", 20), signal, i != 0
        )
        assert out.shape == frame.shape and out.any() and not frame.any()
        assert projection.details["view"] == "dashboard"
        assert projection.details["tracks_json"] == "[]"
        assert projection.details["view_angle"] == 20
