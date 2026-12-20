"""Compare live captures using the timings saved in observations.csv."""

import argparse
import csv
from pathlib import Path

import numpy as np


def summarize(session, warmup):
    values = []
    first = last = skipped = None
    with (session / "observations.csv").open(encoding="utf-8-sig", newline="") as file:
        for i, row in enumerate(csv.DictReader(file)):
            if i < warmup or not row.get("latency_ms"):
                continue
            last = int(row["timestamp_ns"])
            if first is None:
                first = last
                skipped = int(row["skipped_frames"])
            values.append(float(row["latency_ms"]))
            total = int(row["skipped_frames"])
    if len(values) < 2 or first == last:
        raise ValueError(
            "São necessários pelo menos dois quadros ao vivo com métricas após o aquecimento."
        )
    median, p95 = np.percentile(values, [50, 95])
    fps = (len(values) - 1) * 1e9 / (last - first)
    print(
        f"{session} | {len(values)} quadros | {fps:.1f} FPS | mediana {median:.1f} ms | "
        f"p95 {p95:.1f} ms | {total - skipped} pulados"
    )


def main():
    parser = argparse.ArgumentParser(description="Comparar latência de sessões ao vivo")
    parser.add_argument(
        "sessions", type=Path, nargs="+", help="Pastas com observations.csv"
    )
    parser.add_argument(
        "--warmup", type=int, default=5, help="Quadros iniciais a excluir"
    )
    args = parser.parse_args()
    for directory in args.sessions:
        try:
            summarize(directory, args.warmup)
        except (OSError, ValueError) as error:
            parser.error(f"{directory} — {error}")


if __name__ == "__main__":
    main()
