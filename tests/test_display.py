import json

import numpy as np
import pytest

from wifisense.display import Display, Room, View
from wifisense.fusion import Fusion, project, wall_box
from wifisense.signal_buffer import SignalBuffer
from wifisense.tracking import PoseTracker, posture
from wifisense.vision import PoseKeypoint, PoseSkeleton, SceneAnalysis

WALL = "0.31,0.1,0.91,0.15,0.8,0.95,0.27,0.9"


def pose(x):
    return PoseSkeleton(
        tuple(
            PoseKeypoint(i, x + (i % 2) * 0.05, y, 0.9, 0.08)
            for i, y in [
                (11, 0.25),
                (12, 0.25),
                (23, 0.55),
                (24, 0.55),
                (25, 0.7),
                (27, 0.85),
            ]
        )
    )


def test_tracker_associates_when_detector_reorders_and_never_holds_a_pose():
    tracker = PoseTracker()
    pairs = tracker.update(0, [pose(0.1), pose(0.55)])
    assert [t.number for t in pairs] == [1, 2]
    assert not tracker.update(20_000_000, ())
    raw = pose(0.56)
    updated = tracker.update(40_000_000, [raw, pose(0.11)])
    assert [t.number for t in updated] == [2, 1]
    assert 0.55 < updated[0].pose.keypoints[1].x < 0.56
    assert raw.keypoints[1].x == 0.56
    assert tracker.update(800_000_000, [raw])[0].number == 3
    partial = PoseSkeleton(raw.keypoints[:2])
    assert tracker.update(810_000_000, [partial])[0].pose == partial


def test_posture_requires_leg_and_accounts_for_aspect():
    assert posture(pose(0.3), 1) == "estendida"
    partial = pose(0.3).keypoints[:-1]
    assert not posture(PoseSkeleton(partial), 1)
    assert (
        posture(PoseSkeleton((*partial, PoseKeypoint(27, 0.6, 0.70, 1))), 1.5)
        == "flexao"
    )


def test_homography_maps_all_corners_and_drops_depth():
    box = wall_box(WALL)
    pose = PoseSkeleton(
        tuple(
            PoseKeypoint(i, x, y, 1, 0.2)
            for i, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))
        )
    )
    points = project([pose], box, False)[0].keypoints
    assert tuple(v for p in points for v in (p.x, p.y)) == pytest.approx(box)
    assert all(p.z is None for p in points)
    mirrored = project([pose], box, True)[0].keypoints[0]
    assert (mirrored.x, mirrored.y) == (points[1].x, points[1].y)
    assert mirrored.index == 0


@pytest.mark.parametrize(
    "spec",
    ["0,0,1,1,1,0,0,1", "0,0,0,1,1,1,1,0", "0,0,1,0,0.1,0.1,0,1", "0,0,1,0,nan,1,0,1"],
)
def test_invalid_homography(spec):
    with pytest.raises(ValueError):
        wall_box(spec)


def test_view_keys_and_depth():
    assert View().key(ord("3")).mode == "night"
    assert View().key(ord("4")).key(ord("a")).angle == 10
    assert View().key(255) == View()
    assert View().key(ord("5")).key(ord("d")) == View("dashboard", 40)
    room = Room(640, 360, 90)
    assert (
        room.landmark(PoseKeypoint(11, 0.5, 0.4, 1, 0.2))[0]
        > room.landmark(PoseKeypoint(11, 0.5, 0.4, 1))[0]
    )


@pytest.mark.parametrize("mode", ["classic", "night", "room", "camera", "dashboard"])
def test_view_switches_only_on_evidence_and_preserves_raw_data(mode):
    frame = np.full((350, 620, 3), 80, np.uint8)
    fusion = Fusion(None, True, None, wall_box(WALL), False, "", 10)
    display = Display(on_occlusion=True)
    buffer = SignalBuffer()
    buffer._remember_sample(0, {f"amplitude_{i}": i for i in range(448)})
    for t, main, ref in ((0, (pose(0.2),), True), (1, (), True), (2, (), False)):
        analysis = SceneAnalysis(np.zeros(frame.shape[:2], np.uint8), 0, [], main)
        proj = fusion.resolve(
            t,
            analysis,
            (t, frame) if ref else None,
            ([], None),
            reference_poses=(pose(0.4),) if ref else (),
        )
        raw = proj.details["projected_skeletons_json"]
        result = display.render(
            frame, t, analysis, proj, View(mode), buffer.current(t, 1), True
        )
        assert result.shape == frame.shape and not np.array_equal(result, frame)
        assert np.all(frame == 80)
        row = proj.details
        assert row["projected_skeletons_json"] == raw
        assert bool(json.loads(raw)) == ref
        assert row["projection_visible"] == (t == 1)
        tracks = json.loads(row["tracks_json"])
        assert [tr["source"] for tr in tracks] == [["camera1"], ["camera2"], []][t]


def test_wifi_projection_never_appears_without_an_approved_prediction():
    frame = np.zeros((350, 620, 3), np.uint8)
    analysis = SceneAnalysis(frame[:, :, 0], 0, [])

    class Model:
        def predict(self, vector):
            return 0.9, (pose(0.5),)

    fusion = Fusion(None, None, Model(), wall_box(WALL), False, "", 10)
    packets = [(i, {"amplitude_0": 1, "amplitude_1": 2}) for i in range(8)]
    display = Display(on_occlusion=True)
    for t, items in enumerate([packets, []]):
        proj = fusion.resolve(t, analysis, None, (items, None))
        display.render(frame, t, analysis, proj, View("night"), None, True)
        assert proj.details["projection_source"] == "wifi"
        assert proj.details["projection_visible"] == (t == 0)
        assert proj.details["wifi_presence_score"] == (0.9 if t == 0 else "")
