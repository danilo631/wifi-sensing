import csv

import pytest

from wifisense.zones import event, replay, sources


def write_csv(path, count, motion=False):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_ns", "amplitude_0", "amplitude_1"])
        for i in range(count):
            w.writerow([i * 10_000_000, 10 if motion and i > 110 and i % 2 else 1, 2])


def test_merge_and_timeout(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    write_csv(a, 135, True)
    write_csv(b, 300)
    rows = list(replay({"sala": a, "corredor": b}))
    assert [r["state"] for r in rows] == [
        "calibrando",
        "estavel",
        "movimento",
        "incompleto",
    ]
    assert rows[2]["active"] == ["sala"]
    assert rows[-1]["zones"] == {"sala": "sem_sinal", "corredor": "estavel"}
    assert rows[-1]["timestamp_ns"] == 2_340_000_001


def test_missing_zone_never_counts_as_stable():
    assert event(0, {"a": "estavel", "b": "erro"})["state"] == "incompleto"
    assert event(0, {"a": "movimento", "b": "erro"})["active"] == ["a"]


@pytest.mark.parametrize(
    "names", [["../zona=porta"], ["sala"], ["a=x", "b=x"], ["sala=x", "Sala=y"]]
)
def test_invalid_zones(names):
    with pytest.raises(ValueError):
        sources(names)
