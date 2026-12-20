"""Adapters for the Espressif esp-csi csi_recv int8 I/Q wire formats."""

import csv
import json
import math
import time

ESP_COLUMNS = {
    "type",
    "local_timestamp",
    "rssi",
    "noise_floor",
    "channel",
    "len",
    "first_word",
    "data",
}


class CaptureClock:
    """Unwrap 32-bit radio timers, separating sessions after device resets."""

    def __init__(self):
        self.offset_ns = 0
        self.last = None

    def timestamp(self, microseconds, *, radio=False):
        t = microseconds * 1000 + self.offset_ns
        if self.last is not None and t < self.last:
            period = (1 << 32) * 1000
            if radio and self.last - t > period - 10_000_000_000:
                self.offset_ns += period
                t += period
            else:
                # Make even a short reboot break the motion calibration.
                self.offset_ns += self.last + 1_000_000_001 - t
                t = self.last + 1_000_000_001
        self.last = t
        return t


def esp_packet(row):
    """Whitelist signal fields only. Never persist the source MAC."""
    try:
        values = json.loads(row["data"])
        size = int(row["len"])
        bad = int(row["first_word"])
        timestamp = int(row["local_timestamp"])
        rssi = int(row["rssi"])
        noise = int(row["noise_floor"])
        channel = int(row["channel"])
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Campos CSI_DATA inválidos.") from error
    if (
        row.get("type") != "CSI_DATA"
        or not isinstance(values, list)
        or size != len(values)
        or size % 2
        or bad not in (0, 1)
        or not -(1 << 31) <= timestamp < 1 << 32
        or any(type(v) is not int or not -128 <= v <= 127 for v in values)
    ):
        raise ValueError("Pacote CSI_DATA inválido ou incompatível com I/Q int8.")
    skip = 4 if bad else 0
    if size < skip + 4:
        raise ValueError("CSI_DATA sem duas subportadoras válidas.")
    amplitude = [math.hypot(values[i], values[i + 1]) for i in range(skip, size, 2)]
    return {
        "timestamp_ns": time.monotonic_ns(),
        "esp_timestamp_us": timestamp % (1 << 32),
        "rssi": rssi,
        "channel": channel,
        "noise_floor": noise,
        "first_word_invalid": bad,
        "discarded_prefix_bytes": skip,
        "csi_json": json.dumps(values, separators=(",", ":")),
        "amplitude_json": json.dumps(amplitude, separators=(",", ":")),
    }


def esp_line(text):
    try:
        fields = next(csv.reader([text], strict=True))
    except csv.Error as error:
        raise ValueError("CSV CSI_DATA malformado.") from error
    # csi_recv emits a classic and a compact radio header.
    if len(fields) == 25:
        noise, channel, timestamp = 14, 16, 18
    elif len(fields) == 15:
        noise, channel, timestamp = 5, 8, 9
    else:
        raise ValueError("CSI_DATA requer 25 ou 15 campos.")
    return esp_packet(
        {
            "type": fields[0],
            "rssi": fields[3],
            "noise_floor": fields[noise],
            "channel": fields[channel],
            "local_timestamp": fields[timestamp],
            "len": fields[-3],
            "first_word": fields[-2],
            "data": fields[-1],
        }
    )
