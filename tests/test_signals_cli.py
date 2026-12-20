import csv
import json
import math

from wifisense.monitor import main
from wifisense.zones import live


def test_report_has_rhythm_only_when_enabled(tmp_path, capsys):
    data = tmp_path / "signal.csv"
    with data.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_ns", *(f"amplitude_{i}" for i in range(8))])
        for i in range(450):
            offset = math.sin(2 * math.pi * 0.2 * i / 10)
            writer.writerow([i * 100_000_000, *([30 + offset, 30 - offset] * 4)])
    report = tmp_path / "signal.html"
    main(["--csv", str(data), "--report", str(report), "--changes", "--rhythm"])
    output = capsys.readouterr().out
    assert json.loads(output.splitlines()[-1])["rhythm"]["cycles_per_min"] == 12
    rows = json.JSONDecoder().raw_decode(
        report.read_text(encoding="utf8").split("const data=")[1]
    )[0]["rows"]
    assert rows[-1][5][1] == 12
    main(["--csv", str(data), "--changes"])
    assert "rhythm" not in capsys.readouterr().out


def test_failed_zone_does_not_hide_other_zone():
    class Logger:
        def __init__(self, error):
            self.error = error

        def recent_window(self, timestamp_ns, tolerance_ns, size):
            return [], "movimento"

    reader = live({"a": Logger(RuntimeError()), "b": Logger(None)})
    event = next(reader)
    assert event["active"] == ["b"] and event["zones"]["a"] == "erro"
    reader.close()
