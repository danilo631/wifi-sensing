import csv
import json
import math

import pytest

from wifisense.csi import CsiSample, CsiTimeline, synchronize_observations
from wifisense.serial_csi import SerialCsiLogger


def test_nearest_returns_sample_within_tolerance():
    timeline = CsiTimeline(
        [
            CsiSample(100, {"feature_0": 0.5}),
            CsiSample(300, {"feature_0": 1.5}),
        ]
    )

    match = timeline.nearest(240, tolerance_ns=100)

    assert match is not None
    sample, delta_ns = match
    assert sample.timestamp_ns == 300
    assert delta_ns == 60


def test_nearest_ignores_samples_outside_tolerance():
    timeline = CsiTimeline([CsiSample(100, {"feature_0": 0.5})])

    assert timeline.nearest(250, tolerance_ns=100) is None


def test_synchronize_observations_writes_nearest_sample(tmp_path):
    observations = tmp_path / "observations.csv"
    csi = tmp_path / "csi.csv"
    output = tmp_path / "synchronized.csv"
    observations.write_text(
        "frame_index,timestamp_ns,points_json\n0,100000000,[]\n",
        encoding="utf-8",
    )
    csi.write_text(
        "timestamp_ns,esp_timestamp_us,rssi,first_word_invalid,csi_json,amplitude_json\n"
        '101000000,200,-45,0,"[-2,5,10,5]","[1.0,2.0]"\n',
        encoding="utf-8",
    )

    matched = synchronize_observations(
        observations,
        csi,
        output,
        tolerance_ms=2,
    )

    assert matched == 1
    with output.open(newline="", encoding="utf-8") as file:
        row = next(csv.DictReader(file))
    assert row["csi_timestamp_ns"] == "101000000"
    assert row["csi_features_json"] == (
        '{"amplitude_0":1.0,"amplitude_1":2.0,"rssi":-45.0}'
    )


def test_csi_csv_requires_numeric_features(tmp_path):
    csi = tmp_path / "csi.csv"
    csi.write_text("timestamp_ns,feature_0\n1,not-a-number\n", encoding="utf-8")

    with pytest.raises(ValueError, match="linha 2"):
        CsiTimeline.from_csv(csi)


def test_csi_csv_converts_iq_and_discards_invalid_prefix(tmp_path):
    csi = tmp_path / "csi.csv"
    csi.write_text(
        'timestamp_ns,first_word_invalid,rssi,channel,noise_floor,csi_json\n'
        '100,1,-45,6,-96,"[1,2,3,4,3,4]"\n',
        encoding="utf-8",
    )

    sample = CsiTimeline.from_csv(csi).samples[0]

    assert sample.features == {
        "amplitude_0": 5.0,
        "rssi": -45.0,
        "channel": 6.0,
        "noise_floor": -96.0,
    }


def test_serial_packet_parser_preserves_csi_values():
    sample = SerialCsiLogger._parse_line("CSI,12345,-48,4,0,-2,3,10,-11")

    assert sample is not None
    assert sample["esp_timestamp_us"] == 12345
    assert sample["rssi"] == -48
    assert sample["csi_json"] == "[-2,3,10,-11]"
    amplitudes = json.loads(sample["amplitude_json"])
    assert math.isclose(amplitudes[0], math.sqrt(13))
    assert math.isclose(amplitudes[1], math.sqrt(221))


def test_version_two_serial_packet_includes_channel_and_noise_floor():
    sample = SerialCsiLogger._parse_line(
        "CSI2,12345,-48,6,-96,4,0,-2,3,10,-11"
    )

    assert sample is not None
    assert sample["channel"] == 6
    assert sample["noise_floor"] == -96
    assert sample["csi_json"] == "[-2,3,10,-11]"


def test_serial_packet_parser_discards_invalid_prefix_from_amplitudes():
    sample = SerialCsiLogger._parse_line(
        "CSI,12345,-48,6,1,1,2,3,4,3,4"
    )

    assert sample is not None
    assert sample["discarded_prefix_bytes"] == 4
    assert sample["csi_json"] == "[1,2,3,4,3,4]"
    assert sample["amplitude_json"] == "[5.0]"


def test_serial_packet_parser_skips_packet_without_valid_subcarriers():
    sample = SerialCsiLogger._parse_line("CSI,12345,-48,4,1,1,2,3,4")

    assert sample is None


def test_serial_packet_parser_rejects_truncated_payload():
    with pytest.raises(ValueError, match="tamanho declarado"):
        SerialCsiLogger._parse_line("CSI,12345,-48,4,0,-2,3")
