"""Monitor independent ESP32 motion zones on the host's monotonic clock."""

import argparse
import csv
import heapq
import json
import re
import sys
import time
from contextlib import ExitStack, closing
from datetime import datetime
from itertools import groupby
from pathlib import Path

from .csi import iter_csi_samples
from .motion import MotionDetector
from .serial_csi import SerialCsiLogger

TIMEOUT_NS = 1_000_000_000


def sources(items):
    result = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[\w-]{1,48}", name) or not value.strip():
            raise ValueError(
                "Informe zona=fonte. Use letras, números, hífen ou sublinhado na zona."
            )
        if (
            name.casefold() in (key.casefold() for key in result)
            or value in result.values()
        ):
            raise ValueError("Use nomes e fontes distintos por zona.")
        result[name] = value
    return result


def event(t, states):
    active = [name for name, state in states.items() if state == "movimento"]
    if active:
        state = "movimento"
    elif all(s == "estavel" for s in states.values()):
        state = "estavel"
    elif all(s in ("estavel", "calibrando") for s in states.values()):
        state = "calibrando"
    else:
        state = "incompleto"
    return {"timestamp_ns": t, "state": state, "active": active, "zones": states}


def _readings(name, samples):
    detector = MotionDetector()
    for sample in samples:
        yield sample.timestamp_ns, name, detector.update(sample).state


def replay(paths):
    """Merge streams lazily, including expirations during gaps in all inputs."""
    latest = {}
    previous = None
    with ExitStack() as stack:
        streams = []
        for name, path in paths.items():
            stream = stack.enter_context(closing(iter_csi_samples(path)))
            streams.append(_readings(name, stream))
        for t, group in groupby(heapq.merge(*streams), key=lambda item: item[0]):
            for expiry in sorted(
                {
                    ts + TIMEOUT_NS + 1
                    for ts, _ in latest.values()
                    if ts + TIMEOUT_NS + 1 < t
                }
            ):
                latest = {
                    k: v for k, v in latest.items() if expiry - v[0] <= TIMEOUT_NS
                }
                states = {
                    k: latest[k][1] if k in latest else "sem_sinal" for k in paths
                }
                if states != previous:
                    yield event(expiry, states)
                    previous = states
            for _, name, state in group:
                latest[name] = t, state
            states = {
                k: latest[k][1]
                if k in latest and t - latest[k][0] <= TIMEOUT_NS
                else "sem_sinal"
                for k in paths
            }
            if states != previous:
                yield event(t, states)
                previous = states
    if previous is None:
        raise ValueError("Não há amostras CSI nas capturas.")


def live(loggers, seconds=None):
    start = time.monotonic_ns()
    previous = None
    while True:
        now = time.monotonic_ns()
        states = {}
        for name, logger in loggers.items():
            if logger.error is not None:
                states[name] = "erro"
            else:
                _, state = logger.recent_window(now, TIMEOUT_NS, 1)
                states[name] = state or "sem_sinal"
        if states != previous:
            yield event(now, states)
            previous = states
        if all(s == "erro" for s in states.values()) or (
            seconds and now - start >= seconds * 1e9
        ):
            return
        time.sleep(0.05)


def capture(ports, folder, baudrate, seconds):
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Captura em {folder}", file=sys.stderr)
    with ExitStack() as stack:
        loggers = {}
        for name, port in ports.items():
            logger = SerialCsiLogger(port, folder / f"csi-{name}.csv", baudrate)
            logger.start()
            stack.callback(logger.stop)
            loggers[name] = logger
        with (folder / "zones.jsonl").open("x", encoding="utf-8") as output:
            for change in live(loggers, seconds):
                line = json.dumps(change, ensure_ascii=False)
                print(line, file=output, flush=True)
                print(line, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Movimento por zona com um ESP32 por enlace"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--port", action="append", metavar="ZONA=PORTA", help="Repita por ESP32"
    )
    source.add_argument(
        "--csv", action="append", metavar="ZONA=CSV", help="Capturas com relógio comum"
    )
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument(
        "--output-dir", type=Path, help="Nova pasta para captura ao vivo"
    )
    parser.add_argument("--seconds", type=int, help="Duração da captura em segundos")
    args = parser.parse_args(argv)
    if args.csv and (args.output_dir or args.seconds is not None):
        parser.error("--seconds e --output-dir requerem --port")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds deve ser positivo")
    try:
        if args.csv:
            for change in replay(sources(args.csv)):
                print(json.dumps(change, ensure_ascii=False))
        else:
            folder = args.output_dir or Path("runs") / datetime.now().strftime(
                "zonas-%Y%m%d-%H%M%S-%f"
            )
            capture(sources(args.port), folder, args.baudrate, args.seconds)
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
