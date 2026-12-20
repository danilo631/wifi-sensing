"""Stream motion estimates as JSON Lines."""

import argparse
import json
import sys
import time
from contextlib import closing
from dataclasses import asdict

import serial

from .csi import CsiSample, iter_csi_samples
from .motion import MotionDetector
from .serial_csi import SerialCsiLogger


def live_samples(port, baudrate):
    with serial.Serial(port, baudrate=baudrate, timeout=0.5) as connection:
        last_packet = time.monotonic()
        while True:
            if time.monotonic() - last_packet > 5:
                raise ValueError("Sem CSI válido há 5 s. Confira a porta e o firmware.")
            line = connection.readline().decode("ascii", errors="replace").strip()
            if line.startswith("CSI_DROP,"):
                print(line, file=sys.stderr)
            if not line.startswith(("CSI,", "CSI2,")):
                continue
            try:
                row = SerialCsiLogger._parse_line(line)
            except ValueError as error:
                print(error, file=sys.stderr)
                continue
            if row is None:
                continue
            last_packet = time.monotonic()
            amplitudes = json.loads(row["amplitude_json"])
            features = {f"amplitude_{i}": v for i, v in enumerate(amplitudes)}
            if row["channel"] is not None:
                features["channel"] = row["channel"]
            yield CsiSample(row["esp_timestamp_us"] * 1000, features)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Movimento experimental por CSI")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="Captura csi.csv")
    source.add_argument("--port", help="Porta serial do ESP32")
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument(
        "--calibration", type=int, default=100, help="Diferenças em repouso"
    )
    parser.add_argument("--changes", action="store_true", help="Só mudanças de estado")
    args = parser.parse_args(argv)
    try:
        detector = MotionDetector(args.calibration)
        samples = (
            iter_csi_samples(args.csv)
            if args.csv
            else live_samples(args.port, args.baudrate)
        )
        state = None
        ready = False
        with closing(samples):
            for sample in samples:
                reading = detector.update(sample)
                if not args.changes or state != reading.state:
                    print(json.dumps(asdict(reading)), flush=True)
                state = reading.state
                ready |= reading.score is not None
        if not ready:
            parser.error(
                "CSI contínuo insuficiente para concluir a calibração e análise."
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
