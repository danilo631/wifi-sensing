import csv
import json

import numpy as np
import torch

from wifisense.train import (
    CsiSceneNet,
    CsiModelPredictor,
    _balanced_accuracy,
    _frame_features,
    train_csi_model,
)


def _write_session(path, feature_offset):
    path.parent.mkdir(parents=True)
    fields = [
        "timestamp_ns",
        "wall_fraction",
        "points_json",
        "csi_features_json",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in range(40):
            label = "chair" if index % 2 == 0 else "table"
            wall_fraction = 0.0 if (index // 2) % 2 == 0 else 0.5
            features = {
                f"amplitude_{feature}": float(feature + feature_offset + index % 2)
                for feature in range(8)
            }
            features["rssi"] = -45.0
            writer.writerow(
                {
                    "timestamp_ns": index * 100_000_000,
                    "wall_fraction": wall_fraction,
                    "points_json": json.dumps([{"label": label}]),
                    "csi_features_json": json.dumps(features),
                }
            )


def test_training_creates_local_multitask_model_from_sessions(tmp_path):
    runs = tmp_path / "runs"
    _write_session(runs / "session-a" / "synchronized.csv", 0)
    _write_session(runs / "session-b" / "synchronized.csv", 1)

    report = train_csi_model(
        runs_root=runs,
        model_path=tmp_path / "model.pt",
        epochs=1,
    )
    predictor = CsiModelPredictor.from_file(report.model_path)
    prediction = predictor.predict(
        {
            **{f"amplitude_{index}": float(index + 1) for index in range(8)},
            "rssi": -45.0,
        }
    )

    assert report.train_samples == 40
    assert report.validation_samples == 40
    assert report.object_classes == ("chair", "table")
    assert 0 <= report.object_balanced_accuracy <= 1
    assert 0 <= report.wall_balanced_accuracy <= 1
    assert report.model_path.exists()
    assert prediction.object_label in report.object_classes
    assert 0 <= prediction.object_confidence <= 1
    assert 0 <= prediction.wall_confidence <= 1


def test_balanced_accuracy_does_not_hide_a_missed_minority_class():
    expected = np.array([0, 0, 0, 1])
    predicted = np.array([0, 0, 0, 0])

    assert _balanced_accuracy(expected, predicted) == 0.5


def test_radio_metadata_is_included_in_csi_model_features():
    features = {
        "amplitude_0": 1.0,
        "rssi": -50.0,
        "channel": 6.0,
        "noise_floor": -96.0,
    }

    vector = _frame_features(json.dumps(features))

    assert vector.shape == (67,)
    np.testing.assert_allclose(vector[-3:], [-0.5, 6.0 / 14.0, -0.96])


def test_legacy_csi_model_still_predicts_without_radio_metadata(tmp_path):
    model_path = tmp_path / "legacy.pt"
    model = CsiSceneNet(input_size=65, object_classes=2)
    torch.save(
        {
            "format_version": 1,
            "classes": ["chair", "table"],
            "mean": np.zeros(65).tolist(),
            "scale": np.ones(65).tolist(),
            "state_dict": model.state_dict(),
        },
        model_path,
    )

    predictor = CsiModelPredictor.from_file(model_path)
    prediction = predictor.predict(
        {
            "amplitude_0": 1.0,
            "rssi": -45.0,
            "channel": 6.0,
            "noise_floor": -96.0,
        }
    )

    assert prediction.object_label in {"chair", "table"}
