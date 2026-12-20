import csv
import json
import math
import threading
import time
from collections import deque
from pathlib import Path

import serial
from serial import SerialException

from .csi import CsiSample
from .esp import esp_line
from .motion import MotionDetector


def serial_lines(connection):
    """Read available bytes in blocks. Empty results let callers poll stop/timeout."""
    if not hasattr(connection, "in_waiting"):
        # File-like serial adapters may expose only a line-oriented API.
        while True:
            yield connection.readline()
    buffer = bytearray()
    discard = False
    while True:
        chunk = connection.read(min(8192, connection.in_waiting or 1))
        if not chunk:
            yield b""
            continue
        buffer.extend(chunk)
        while (end := buffer.find(b"\n")) >= 0:
            if not discard and end <= 8192:
                yield bytes(buffer[:end])
            else:
                yield b""
            del buffer[: end + 1]
            discard = False
        if len(buffer) > 8192:
            buffer.clear()
            discard = True
        # Even a continuous stream of unterminated data must remain cancellable.
        if buffer or discard:
            yield b""


class SerialCsiLogger:
    def __init__(self, port: str, output_path: str | Path, baudrate: int = 921600):
        self.port_name = port
        self.output_path = Path(output_path)
        self.baudrate = baudrate
        self.sample_count = 0
        self.dropped_count = 0
        self.invalid_count = 0
        self.last_invalid_error: str | None = None
        self.error: Exception | None = None
        self._stop = threading.Event()
        self._motion = MotionDetector()
        self._samples_lock = threading.Lock()
        self._recent_samples: deque[tuple[int, dict[str, float], str]] = deque(
            maxlen=256
        )
        self._esp_clock_offset_ns: int | None = None
        self._last_esp_timestamp_us: int | None = None
        self._thread: threading.Thread | None = None
        self._serial: serial.Serial | None = None

    def start(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._serial = serial.Serial(
            self.port_name,
            baudrate=self.baudrate,
            timeout=0.2,
        )
        self._thread = threading.Thread(
            target=self._read_loop,
            name="esp32-csi-reader",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            if self._thread.is_alive():
                raise RuntimeError("A thread de leitura CSI não encerrou.")
        if self._serial is not None:
            self._serial.close()
            self._serial = None
        if self.error is not None:
            raise RuntimeError(
                f"Falha ao ler CSI da porta {self.port_name}."
            ) from self.error

    def nearest_sample(
        self,
        timestamp_ns: int,
        tolerance_ns: int,
    ) -> tuple[dict[str, float], int] | None:
        if tolerance_ns < 0:
            raise ValueError("A tolerância de CSI não pode ser negativa.")
        with self._samples_lock:
            samples = tuple(self._recent_samples)
        if not samples:
            return None
        sample_timestamp_ns, features, _ = min(
            samples,
            key=lambda sample: abs(sample[0] - timestamp_ns),
        )
        delta_ns = abs(sample_timestamp_ns - timestamp_ns)
        if delta_ns > tolerance_ns:
            return None
        return features, delta_ns

    def _remember_sample(self, timestamp_ns: int, features: dict[str, float]) -> None:
        state = "sem_sinal"
        if "amplitude_1" in features:
            state = self._motion.update(CsiSample(timestamp_ns, features)).state
        with self._samples_lock:
            self._recent_samples.append((timestamp_ns, features, state))

    def recent_window(self, timestamp_ns, tolerance_ns, size):
        """Only packets already captured at frame time can supervise a pose."""
        with self._samples_lock:
            window = []
            for t, features, state in reversed(self._recent_samples):
                if t > timestamp_ns:
                    continue
                if not window and timestamp_ns - t > tolerance_ns:
                    return [], None
                if not window:
                    motion = state
                window.append((t, features))
                if len(window) == size:
                    break
        return (window[::-1], motion) if window else ([], None)

    def _map_esp_timestamp(
        self, esp_timestamp_us: int, host_received_ns: int, *, radio=False
    ) -> int:
        if (
            self._last_esp_timestamp_us is not None
            and esp_timestamp_us < self._last_esp_timestamp_us
        ):
            if (
                radio
                and self._last_esp_timestamp_us - esp_timestamp_us
                > (1 << 32) - 10_000_000
            ):
                self._esp_clock_offset_ns += (1 << 32) * 1000
            else:
                self._esp_clock_offset_ns = None
                self._motion = MotionDetector()
                with self._samples_lock:
                    self._recent_samples.clear()
        if self._esp_clock_offset_ns is None:
            self._esp_clock_offset_ns = host_received_ns - esp_timestamp_us * 1_000
        self._last_esp_timestamp_us = esp_timestamp_us
        return esp_timestamp_us * 1_000 + self._esp_clock_offset_ns

    def _read_loop(self) -> None:
        assert self._serial is not None
        try:
            with self.output_path.open("w", newline="", encoding="utf-8") as file:
                fields = [
                    "timestamp_ns",
                    "esp_timestamp_us",
                    "rssi",
                    "channel",
                    "noise_floor",
                    "first_word_invalid",
                    "discarded_prefix_bytes",
                    "csi_json",
                    "amplitude_json",
                ]
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                file.flush()
                pending_flush = 0

                lines = serial_lines(self._serial)
                while not self._stop.is_set():
                    line = next(lines)
                    if not line:
                        continue
                    text = line.decode("utf-8", errors="replace").strip()
                    if text.startswith("CSI_DROP,"):
                        try:
                            count = int(text.split(",", 1)[1])
                            if count < 0:
                                raise ValueError
                        except ValueError:
                            self.invalid_count += 1
                            self.last_invalid_error = "Contagem CSI_DROP inválida."
                        else:
                            self.dropped_count += count
                        continue
                    if not text.startswith(("CSI,", "CSI2,", "CSI_DATA,")):
                        continue
                    try:
                        sample = self._parse_line(text)
                    except ValueError as error:
                        self.invalid_count += 1
                        self.last_invalid_error = str(error)
                        continue
                    if sample is None:
                        self.invalid_count += 1
                        self.last_invalid_error = "CSI sem subportadoras válidas após remover prefixo inválido."
                        continue
                    amplitude_values = json.loads(sample["amplitude_json"])
                    features = {
                        f"amplitude_{index}": float(value)
                        for index, value in enumerate(amplitude_values)
                    }
                    features["rssi"] = float(sample["rssi"])
                    if sample["channel"] is not None:
                        features["channel"] = float(sample["channel"])
                    if sample["noise_floor"] is not None:
                        features["noise_floor"] = float(sample["noise_floor"])
                    esp_timestamp_us = int(sample["esp_timestamp_us"])
                    host_received_ns = int(sample["timestamp_ns"])
                    sample_timestamp_ns = self._map_esp_timestamp(
                        esp_timestamp_us,
                        host_received_ns,
                        radio=text.startswith("CSI_DATA,"),
                    )
                    sample["timestamp_ns"] = sample_timestamp_ns
                    self._remember_sample(sample_timestamp_ns, features)
                    writer.writerow(sample)
                    self.sample_count += 1
                    pending_flush += 1
                    if pending_flush >= 32:
                        file.flush()
                        pending_flush = 0
        except (OSError, SerialException, ValueError) as error:
            self.error = error
            self._stop.set()

    @staticmethod
    def _parse_line(line: str) -> dict[str, object] | None:
        if line.startswith("CSI_DATA,"):
            return esp_line(line)
        fields = line.split(",")
        if fields[0] == "CSI":
            if len(fields) < 6:
                raise ValueError("Pacote CSI serial malformado.")
            timestamp_field, rssi_field, length_field, invalid_field = fields[1:5]
            channel = None
            noise_floor = None
            csi_values = fields[5:]
        elif fields[0] == "CSI2":
            if len(fields) < 8:
                raise ValueError("Pacote CSI serial malformado.")
            (
                timestamp_field,
                rssi_field,
                channel_field,
                noise_floor_field,
                length_field,
                invalid_field,
            ) = fields[1:7]
            try:
                channel = int(channel_field)
                noise_floor = int(noise_floor_field)
            except ValueError as error:
                raise ValueError(
                    "Campo numérico inválido no pacote CSI serial."
                ) from error
            csi_values = fields[7:]
        else:
            raise ValueError("Pacote CSI serial malformado.")
        try:
            esp_timestamp_us = int(timestamp_field)
            rssi = int(rssi_field)
            payload_length = int(length_field)
            first_word_invalid = int(invalid_field)
            csi_values = [int(value) for value in csi_values]
        except ValueError as error:
            raise ValueError("Campo numérico inválido no pacote CSI serial.") from error
        if payload_length != len(csi_values):
            raise ValueError("O tamanho declarado do CSI não corresponde ao payload.")
        if not 0 <= first_word_invalid <= 1:
            raise ValueError("first_word_invalid deve ser 0 ou 1.")
        if any(value < -128 or value > 127 for value in csi_values):
            raise ValueError("Valor CSI fora do intervalo int8.")
        if len(csi_values) % 2:
            raise ValueError("O CSI precisa conter pares I/Q completos.")

        discarded_prefix_bytes = 4 if first_word_invalid else 0
        valid_values = csi_values[discarded_prefix_bytes:]
        if len(valid_values) < 2:
            return None
        amplitudes = [
            math.hypot(valid_values[index], valid_values[index + 1])
            for index in range(0, len(valid_values), 2)
        ]

        return {
            "timestamp_ns": time.monotonic_ns(),
            "esp_timestamp_us": esp_timestamp_us,
            "rssi": rssi,
            "channel": channel,
            "noise_floor": noise_floor,
            "first_word_invalid": first_word_invalid,
            "discarded_prefix_bytes": discarded_prefix_bytes,
            "csi_json": json.dumps(csi_values, separators=(",", ":")),
            "amplitude_json": json.dumps(amplitudes, separators=(",", ":")),
        }
