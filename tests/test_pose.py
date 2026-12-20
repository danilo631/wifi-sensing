import csv
import json

import numpy as np
import pytest
import torch

from wifisense.fusion import Fusion, project, wall_box
from wifisense.pose import (
    JOINTS,
    ROLES,
    PosePredictor,
    approved,
    encode_window,
    target_for,
    train_pose,
)
from wifisense.serial_csi import SerialCsiLogger
from wifisense.vision import PoseKeypoint, PoseSkeleton, SceneAnalysis


def skeleton(x):
    return PoseSkeleton(
        tuple(
            PoseKeypoint(j, x + (i % 2) * 0.06, 0.15 + i * 0.04, 0.9)
            for i, j in enumerate(JOINTS)
        )
    )


def packets(strength=1):
    return [
        (t * 10_000_000, {"amplitude_0": strength, "amplitude_1": 2.0, "channel": 6})
        for t in range(8)
    ]


def test_causal_window(tmp_path):
    logger = SerialCsiLogger("COM1", tmp_path / "raw.csv")
    for t, features in packets():
        logger._remember_sample(t, features)
    assert not logger.recent_window(100_000_000, 1, 8)[0]
    assert len(logger.recent_window(60_000_000, 1, 8)[0]) == 7
    window, state = logger.recent_window(70_000_000, 1, 8)
    assert state == "calibrando"
    assert encode_window(window).shape == (8, 34)
    assert encode_window(window[:-1]) is None
    assert encode_window(window[:-1] + [(500_000_000, window[-1][1])]) is None
    window[-1][1]["channel"] = 1
    assert encode_window(window) is None


def test_no_ambiguous_teacher_or_false_empty():
    pose = skeleton(0.3)
    assert target_for("train-person", ()) is None
    assert target_for("train-person", (pose, pose)) is None
    assert target_for("train-empty", (pose,)) is None
    assert target_for("train-empty", ()) == []
    assert len(target_for("train-person", (pose,))) == 17
    assert target_for("train-person", (PoseSkeleton(pose.keypoints[:8]),)) is None


def test_reference_projection_and_missing_frame():
    pose = skeleton(0.25)
    box = wall_box("0.2,0.1,0.6,0.9")
    assert project((pose,), box, True)[0].keypoints[0].x == pytest.approx(0.5)
    with pytest.raises(ValueError):
        wall_box("0,0,1,nan")

    class Detector:
        def detect(self, *args):
            return (pose,)

    fusion = Fusion(None, Detector(), None, box, False, "", 1)
    analysis = SceneAnalysis(np.zeros((240, 320)), 0, [])
    frame = np.zeros((240, 320, 3), np.uint8)
    row = fusion.apply(frame, 0, analysis, (0, frame.copy()), ([], None))
    assert json.loads(row["projected_skeletons_json"])[0][0]["x"] == pytest.approx(0.3)
    assert row["projection_source"] == "camera2"
    assert row["wifi_presence_score"] == ""
    row = fusion.apply(frame, 1, analysis, None, ([], None))
    assert row["projected_skeletons_json"] == "[]"
    assert row["reference_skeletons_json"] == ""


def test_train_holdout_and_inference(tmp_path):
    # Intentionally separable synthetic signals exercise the pipeline, not real-world accuracy.
    rng = np.random.default_rng(9)
    for role in ROLES:
        session = tmp_path / role
        session.mkdir()
        with (session / "observations.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["pose_session", "pose_csi_ns", "pose_input_json", "pose_target_json"]
            )
            for i in range(64):
                strength = (1 if i % 2 else 5) if role.endswith("person") else 2.4
                vector = encode_window(packets(strength + rng.normal(0, 0.01)))
                poses = (
                    (skeleton(0.25 if i % 2 else 0.65),)
                    if role.endswith("person")
                    else ()
                )
                w.writerow(
                    [
                        role,
                        i,
                        json.dumps(vector.tolist()),
                        json.dumps(target_for(role, poses)),
                    ]
                )
    path = tmp_path / "pose.pt"
    report = train_pose(tmp_path, path, epochs=80)
    assert report.train == report.validation == 128
    assert approved(report.metrics), report
    predictor = PosePredictor(path)
    assert not predictor.predict(encode_window(packets(2.4)))[1]
    assert len(predictor.predict(encode_window(packets(1)))[1][0].keypoints) == 17
    assert predictor.predict(np.full((8, 34), 1e6, dtype=np.float32)) == (None, ())
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["metrics"]["specificity"] = 0.1
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="bloqueado"):
        PosePredictor(path)


def test_missing_sessions_and_static_pose_blocked(tmp_path):
    with pytest.raises(ValueError, match="train-person"):
        train_pose(tmp_path)
    assert not approved(
        {"pck": 0.95, "baseline": 0.94, "sensitivity": 1.0, "specificity": 1.0}
    )


def test_auto_wall_and_no_wifi_fallback():
    class Model:
        def predict(self, x):
            return 0.95, (skeleton(0.3),)

    fusion = Fusion(None, None, Model(), "auto", False, "", 20)
    mask = np.zeros((240, 320), np.uint8)
    frame = np.zeros((240, 320, 3), np.uint8)
    analysis = SceneAnalysis(mask, 0, [])
    snapshot = (packets(), "movimento")
    row = fusion.apply(frame, 0, analysis, None, snapshot)
    assert row["projected_skeletons_json"] == "[]"
    mask[40:200, 100:300] = 1
    row = fusion.apply(frame, 0, analysis, None, snapshot)
    assert row["projection_source"] == "wifi"
    assert row["wifi_presence_score"] == 0.95
    points = json.loads(row["projected_skeletons_json"])[0]
    assert len(points) == 17
    assert points[0]["x"] == pytest.approx(0.5)
    row = fusion.apply(frame, 1, analysis, None, ([], "movimento"))
    assert row["projected_skeletons_json"] == "[]"
    assert row["wifi_presence_score"] == ""


def test_supervision_uses_reference_time_and_unprojected_points(tmp_path):
    class Reference:
        def detect(self, image, timestamp_ms):
            assert timestamp_ms == 70
            return (skeleton(0.25),)

    serial = SerialCsiLogger("COM1", tmp_path / "test.csv")
    for t, features in packets():
        serial._remember_sample(t, features)
    serial._remember_sample(
        90_000_000, {"amplitude_0": 90, "amplitude_1": 2, "channel": 6}
    )
    fusion = Fusion(
        serial,
        Reference(),
        None,
        (0.2, 0.1, 0.8, 0.9),
        True,
        "train-person",
        100_000_000,
    )
    frame = np.zeros((240, 320, 3), np.uint8)
    analysis = SceneAnalysis(np.zeros((240, 320), np.uint8), 0, [], (skeleton(0.7),))
    match = (70_000_000, frame.copy())
    snapshot = fusion.snapshot(90_000_000, match)
    result = fusion.apply(frame, 90_000_000, analysis, match, snapshot)
    assert result["pose_csi_ns"] == 70_000_000
    assert json.loads(result["pose_target_json"])[0][0] == 0.25
    assert json.loads(result["projected_skeletons_json"])[0][0]["x"] == pytest.approx(
        0.65
    )
    np.testing.assert_allclose(
        json.loads(result["pose_input_json"]), encode_window(packets())
    )
    missing = fusion.apply(
        frame, 90_000_000, analysis, None, fusion.snapshot(90_000_000, None)
    )
    assert missing["pose_target_json"] == ""
    assert missing["pose_input_json"] == ""


def test_duplicate_capture_rejected(tmp_path):
    for role in ("train-empty", "validation-empty"):
        folder = tmp_path / role
        folder.mkdir()
        with (folder / "observations.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["pose_session", "pose_csi_ns", "pose_input_json", "pose_target_json"]
            )
            writer.writerow(
                [role, 25, json.dumps(encode_window(packets()).tolist()), "[]"]
            )
    with pytest.raises(ValueError, match="duplicada"):
        train_pose(tmp_path)
