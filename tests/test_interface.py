"""Use a virtual display on headless Linux to include the Tk workflow."""

from types import SimpleNamespace

import numpy as np
import pytest

from wifisense.display import GREEN, View, _signal_panel
from wifisense.signal_buffer import SignalBuffer


def test_few_subcarriers_leave_the_graph_labels_clear():
    buf = SignalBuffer()
    buf._remember_sample(0, {"amplitude_0": 10, "amplitude_1": 5})
    image = np.zeros((480, 640, 3), np.uint8)
    _signal_panel(image, buf.current(0, 1), 0.44)
    bars = (image == GREEN).all(axis=2)
    assert bars[447, :].sum() >= 100
    assert not bars[400:419, :].any()


def test_wall_selection_and_switching_views(monkeypatch, tmp_path):
    tk = pytest.importorskip("tkinter")
    from wifisense.gui import SensingApp
    from wifisense.metrics import SessionMetrics
    from wifisense.widgets import WallPicker

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Execute com tela ou xvfb-run")
    try:
        monkeypatch.setattr(SensingApp, "_available_ports", staticmethod(list))
        app = SensingApp(root)
        assert app.summary_button.instate(["disabled"])
        SessionMetrics(0, "csv").save(tmp_path, False, 0, 100)
        app._events.put(("capture_done", str(tmp_path)))
        app._poll_queues()
        assert not app.summary_button.instate(["disabled"])
        app.summary_button.invoke()
        summary = next(
            widget
            for widget in root.winfo_children()
            if isinstance(widget, tk.Toplevel)
        )
        assert summary.title() == "Resumo da sessão"
        summary.destroy()
        app.view_name.set("Painel")
        assert app._view == View("dashboard", 25)
        app.view_name.set("Sala 3D")
        app.angle.set(-35)
        assert app._view == View("room", -35)
        picker = WallPicker(root, np.zeros((200, 320, 3), np.uint8), app.box)
        for x, y in [(0, 0), (319, 0), (319, 199), (0, 199)]:
            picker._click(SimpleNamespace(x=x, y=y))
        picker._undo()
        assert picker.apply.instate(["disabled"])
        picker._click(SimpleNamespace(x=0, y=199))
        picker.apply.invoke()
        assert list(map(float, app.box.get().split(","))) == [0, 0, 1, 0, 1, 1, 0, 1]
    finally:
        root.destroy()
