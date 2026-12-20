"""Bounded preview with exact session counters."""

import json
from pathlib import Path


class Session:
    def __init__(self):
        self.count = self.events = self.gaps = self.invalid = 0
        self.first = self.last = self.state = None
        self.stride = 1
        self.rows = []

    def add(self, sample, reading, rhythm=None):
        t = sample.timestamp_ns
        if self.first is None:
            self.first = t
        elif t - self.last > 1_000_000_000:
            self.gaps += 1
        self.events += reading.state == "movimento" and self.state != reading.state
        self.invalid += reading.state == "sem_sinal"
        self.state = reading.state
        self.last = t
        self.count += 1
        if len(self.rows) >= 4096:
            self.rows = self.rows[::2]
            self.stride *= 2
        if (self.count - 1) % self.stride:
            return
        values = [v for k, v in sample.features.items() if k.startswith("amplitude_")]
        self.rows.append(
            [
                round((t - self.first) / 1e9, 6),
                self.state,
                reading.score,
                reading.threshold,
                [round(v, 3) for v in values[:128]],
                [
                    rhythm.state,
                    rhythm.cycles_per_min,
                    rhythm.concentration,
                    rhythm.carriers,
                ]
                if rhythm
                else None,
            ]
        )

    def write(self, path):
        seconds = (self.last - self.first) / 1e9
        data = {
            "count": self.count,
            "events": self.events,
            "gaps": self.gaps,
            "invalid": self.invalid,
            "seconds": round(seconds, 3),
            "hz": round((self.count - 1) / seconds, 2) if seconds else None,
            "stride": self.stride,
            "rows": self.rows,
        }
        template = Path(__file__).with_name("session.html").read_text(encoding="utf-8")
        with open(path, "x", encoding="utf-8") as output:
            output.write(
                template.replace("__SESSION__", json.dumps(data, allow_nan=False))
            )
