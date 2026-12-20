"""Stream motion estimates as JSON Lines."""

import argparse
import csv
import json
import sys
import time
from contextlib import closing, nullcontext
from dataclasses import asdict

import serial

from .csi import CsiSample, iter_csi_samples
from .esp import CaptureClock
from .motion import MotionDetector
from .serial_csi import SerialCsiLogger, serial_lines


def live_samples(port, baudrate, recording=None):
    writer = None
    clock = CaptureClock()
    with serial.Serial(port, baudrate=baudrate, timeout=0.5) as connection:
        last_packet = time.monotonic()
        lines = serial_lines(connection)
        while True:
            if time.monotonic() - last_packet > 5:
                raise ValueError("Sem CSI válido há 5 s. Confira a porta e o firmware.")
            line = next(lines).decode("ascii", errors="replace").strip()
            if line.startswith("CSI_DROP,"):
                print(line, file=sys.stderr)
            if not line.startswith(("CSI,", "CSI2,", "CSI_DATA,")):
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
            timestamp = clock.timestamp(
                row["esp_timestamp_us"], radio=line.startswith("CSI_DATA,")
            )
            if recording is not None:
                if writer is None:
                    writer = csv.DictWriter(recording, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow({**row, "timestamp_ns": timestamp})
            yield CsiSample(timestamp, features)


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
    parser.add_argument("--record", help="Gravar CSI serial em novo CSV")
    parser.add_argument("--report", help="Criar painel HTML local ao encerrar")
    parser.add_argument(
        "--rhythm",
        action="store_true",
        help="Procurar oscilações de 6 a 30 ciclos/min no sinal estável",
    )
    args = parser.parse_args(argv)
    if args.record and not args.port:
        parser.error("--record requer --port")
    try:
        with (
            open(args.record, "x", encoding="utf-8", newline="", buffering=1)
            if args.record
            else nullcontext()
        ) as recording:
            run(args, recording)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


def run(args, recording):
    from .report import Session

    rhythm = None
    if args.rhythm:
        from .rhythm import RhythmDetector

        rhythm = RhythmDetector()
    detector = MotionDetector(args.calibration)
    session = Session() if args.report else None
    samples = (
        iter_csi_samples(args.csv)
        if args.csv
        else live_samples(args.port, args.baudrate, recording)
    )
    state = None
    ready = False
    try:
        with closing(samples):
            for sample in samples:
                reading = detector.update(sample)
                pattern = rhythm.update(sample, reading) if rhythm else None
                if session is not None:
                    session.add(sample, reading, pattern)
                key = (
                    (reading.state, pattern.state, pattern.cycles_per_min)
                    if pattern
                    else reading.state
                )
                if not args.changes or state != key:
                    output = asdict(reading)
                    if pattern:
                        output["rhythm"] = asdict(pattern)
                    print(json.dumps(output), flush=True)
                state = key
                ready |= reading.score is not None
    except KeyboardInterrupt:
        pass
    finally:
        if session and session.count:
            session.write(args.report)
    if not ready:
        raise ValueError(
            "CSI contínuo insuficiente para concluir a calibração e análise."
        )


if __name__ == "__main__":
    main()
