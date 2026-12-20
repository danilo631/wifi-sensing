import bisect
import csv
import json
import math
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .esp import ESP_COLUMNS, CaptureClock, esp_packet


@dataclass(frozen=True)
class CsiSample:
    timestamp_ns: int
    features: dict[str, float]


def iter_csi_samples(path: str | Path) -> Iterator[CsiSample]:
    metadata_columns = {
        "timestamp_ns",
        "esp_timestamp_us",
        "rssi",
        "channel",
        "noise_floor",
        "first_word_invalid",
        "discarded_prefix_bytes",
        "csi_json",
        "amplitude_json",
    }
    previous_timestamp_ns = None
    with Path(path).open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        esp = ESP_COLUMNS.issubset(reader.fieldnames or ())
        clock = CaptureClock()
        if not esp and "timestamp_ns" not in (reader.fieldnames or ()):
            raise ValueError("O CSV CSI precisa ter a coluna timestamp_ns.")

        for row_number, row in enumerate(reader, start=2):
            try:
                if esp:
                    row = esp_packet(row)
                    row["timestamp_ns"] = clock.timestamp(
                        row["esp_timestamp_us"], radio=True
                    )
                timestamp_ns = int(row["timestamp_ns"])
                if row.get("amplitude_json"):
                    raw_values = json.loads(row["amplitude_json"])
                    prefix = "amplitude"
                elif row.get("csi_json"):
                    raw_values = json.loads(row["csi_json"])
                    if "first_word_invalid" in row:
                        discarded_prefix = 4 if row["first_word_invalid"] == "1" else 0
                        raw_values = raw_values[discarded_prefix:]
                        if len(raw_values) % 2:
                            raise ValueError(
                                "O CSI precisa conter pares I/Q completos."
                            )
                        raw_values = [
                            math.hypot(raw_values[index], raw_values[index + 1])
                            for index in range(0, len(raw_values), 2)
                        ]
                        prefix = "amplitude"
                    else:
                        prefix = "csi"
                else:
                    raw_values = None
                    prefix = ""

                if raw_values is not None:
                    if not isinstance(raw_values, list):
                        raise ValueError("O campo CSI JSON precisa ser uma lista.")
                    features = {
                        f"{prefix}_{index}": float(value)
                        for index, value in enumerate(raw_values)
                    }
                    if row.get("rssi") not in (None, ""):
                        features["rssi"] = float(row["rssi"])
                    for metadata in ("channel", "noise_floor"):
                        if row.get(metadata) not in (None, ""):
                            features[metadata] = float(row[metadata])
                else:
                    features = {
                        name: float(value)
                        for name, value in row.items()
                        if name not in metadata_columns and value not in (None, "")
                    }
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Timestamp ou feature inválida na linha {row_number}."
                ) from error

            if not features:
                raise ValueError(
                    f"Nenhuma feature CSI encontrada na linha {row_number}."
                )
            if not all(math.isfinite(value) for value in features.values()):
                raise ValueError(f"Feature não finita na linha {row_number}.")
            if (
                previous_timestamp_ns is not None
                and timestamp_ns < previous_timestamp_ns
            ):
                raise ValueError(
                    f"As amostras CSI estão fora de ordem na linha {row_number}."
                )
            previous_timestamp_ns = timestamp_ns
            yield CsiSample(timestamp_ns, features)


class CsiTimeline:
    def __init__(self, samples: list[CsiSample]) -> None:
        if not samples:
            raise ValueError("O CSV CSI não contém amostras.")
        timestamps = [sample.timestamp_ns for sample in samples]
        if timestamps != sorted(timestamps):
            raise ValueError("As amostras CSI devem estar ordenadas por timestamp.")
        self.samples = samples
        self.timestamps = timestamps

    @classmethod
    def from_csv(cls, path: str | Path) -> "CsiTimeline":
        return cls(list(iter_csi_samples(path)))

    def nearest(
        self,
        timestamp_ns: int,
        tolerance_ns: int,
    ) -> tuple[CsiSample, int] | None:
        position = bisect.bisect_left(self.timestamps, timestamp_ns)
        candidates = []
        if position < len(self.samples):
            candidates.append(self.samples[position])
        if position > 0:
            candidates.append(self.samples[position - 1])
        if not candidates:
            return None

        sample = min(candidates, key=lambda item: abs(item.timestamp_ns - timestamp_ns))
        delta_ns = abs(sample.timestamp_ns - timestamp_ns)
        if delta_ns > tolerance_ns:
            return None
        return sample, delta_ns


def synchronize_observations(
    observations_path: str | Path,
    csi_path: str | Path,
    output_path: str | Path,
    tolerance_ms: float = 100,
) -> int:
    if not math.isfinite(tolerance_ms) or tolerance_ms < 0:
        raise ValueError("A tolerância não pode ser negativa.")
    observations_path = Path(observations_path)
    csi_path = Path(csi_path)
    output_path = Path(output_path)
    resolved_output = output_path.resolve()
    if resolved_output in (observations_path.resolve(), csi_path.resolve()):
        raise ValueError(
            "O arquivo de saída não pode sobrescrever um arquivo de entrada."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matched_count = 0

    with closing(iter_csi_samples(csi_path)) as samples:
        previous = None
        following = next(samples, None)
        if following is None:
            raise ValueError("O CSV CSI não contém amostras.")

        with observations_path.open("r", newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or "timestamp_ns" not in reader.fieldnames:
                raise ValueError("O CSV de observações precisa ter timestamp_ns.")
            fieldnames = list(reader.fieldnames) + [
                "csi_timestamp_ns",
                "csi_delta_ms",
                "csi_features_json",
            ]
            with output_path.open("w", newline="", encoding="utf-8") as destination:
                writer = csv.DictWriter(destination, fieldnames=fieldnames)
                writer.writeheader()
                previous_observation_ns = None
                for row_number, row in enumerate(reader, start=2):
                    try:
                        timestamp_ns = int(row["timestamp_ns"])
                    except (TypeError, ValueError) as error:
                        raise ValueError(
                            f"Timestamp inválido na linha {row_number} das observações."
                        ) from error
                    if (
                        previous_observation_ns is not None
                        and timestamp_ns < previous_observation_ns
                    ):
                        raise ValueError(
                            f"As observações estão fora de ordem na linha {row_number}."
                        )
                    previous_observation_ns = timestamp_ns

                    while (
                        following is not None and following.timestamp_ns < timestamp_ns
                    ):
                        previous = following
                        following = next(samples, None)
                    candidates = [
                        sample for sample in (previous, following) if sample is not None
                    ]
                    sample = min(
                        candidates,
                        key=lambda item: abs(item.timestamp_ns - timestamp_ns),
                    )
                    delta_ns = abs(sample.timestamp_ns - timestamp_ns)
                    if delta_ns > round(tolerance_ms * 1_000_000):
                        row.update(
                            csi_timestamp_ns="",
                            csi_delta_ms="",
                            csi_features_json="",
                        )
                    else:
                        row.update(
                            csi_timestamp_ns=sample.timestamp_ns,
                            csi_delta_ms=f"{delta_ns / 1_000_000:.3f}",
                            csi_features_json=json.dumps(
                                sample.features,
                                separators=(",", ":"),
                            ),
                        )
                        matched_count += 1
                    writer.writerow(row)

    return matched_count
