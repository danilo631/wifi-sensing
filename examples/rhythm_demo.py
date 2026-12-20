"""Generate an artificial 14 cycles/minute pattern with jitter and isolated spikes."""

import csv
import math
import random
import sys

rng = random.Random(73)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["timestamp_ns", *(f"amplitude_{i}" for i in range(12))])
for i in range(1000):
    t = i * 0.05 + rng.uniform(0, 0.005)
    wave = math.sin(2 * math.pi * 14 * t / 60)
    gain = 1 + 0.08 * math.sin(2 * math.pi * t / 5)
    values = [
        gain * (30 + (1 if k % 2 else -1) * wave + rng.gauss(0, 0.04))
        for k in range(12)
    ]
    if i % 151 == 0:
        values[0] += 18
    writer.writerow([round(t * 1e9), *values])
