"""Generate a reproducible synthetic CSI session for wifisense-motion."""

import csv
import random
import sys

rng = random.Random(42)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["timestamp_ns", "amplitude_0", "amplitude_1"])
for i in range(200):
    shift = 6 if 120 <= i < 160 and i % 2 else 0
    writer.writerow([i * 50_000_000, 10 + shift + rng.random(), 20 - shift])
