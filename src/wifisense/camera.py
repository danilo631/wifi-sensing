"""Camera source selection and timestamped live/file readers."""

import math
import queue
import re
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np


def camera_source(value: str | int) -> int | str:
    source = str(value).strip()
    if re.fullmatch(r"[0-9]{1,4}", source):
        return int(source)
    if re.fullmatch(r"/dev/video[0-9]+", source):
        return source
    url = urlsplit(source)
    if url.scheme in ("http", "https", "rtsp", "rtsps") and url.hostname:
        return source
    if Path(source).is_file():
        return str(Path(source).resolve())
    raise ValueError(
        "Informe um índice USB, /dev/videoN, HTTP(S), RTSP(S) ou arquivo de vídeo."
    )


def is_file(source):
    return (
        isinstance(source, str)
        and not source.startswith("/dev/video")
        and "://" not in source
    )


class _LatestFrameReader:
    def __init__(self, capture: cv2.VideoCapture) -> None:
        self.capture = capture
        self.frames: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=1)
        self.error: Exception | None = None
        self.skipped_frames = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._read_loop,
            name="wifi-sensing-camera-reader",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def next_frame(self, timeout: float = 0.25) -> tuple[int, np.ndarray] | None:
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            if self.error is not None:
                raise RuntimeError(
                    "O stream da câmera foi interrompido."
                ) from self.error
            return None

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            self.capture.release()
            self._thread.join(timeout=2)
        if self._thread.is_alive():
            raise RuntimeError("A thread de leitura da câmera não encerrou.")

    def _read_loop(self) -> None:
        try:
            while not self._stop.is_set():
                success, frame = self.capture.read()
                timestamp_ns = time.monotonic_ns()
                if not success or frame is None:
                    if not self._stop.is_set():
                        self.error = RuntimeError("O stream da câmera terminou.")
                    return

                try:
                    self.frames.put_nowait((timestamp_ns, frame))
                except queue.Full:
                    try:
                        self.frames.get_nowait()
                        self.skipped_frames += 1
                    except queue.Empty:
                        pass
                    self.frames.put_nowait((timestamp_ns, frame))
        except Exception as error:  # noqa: BLE001 - forward worker errors to the UI
            self.error = error


class VideoReader:
    """Read every file frame on its native constant-rate timeline."""

    def __init__(self, capture):
        self.capture = capture
        self.fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(self.fps) or not 0 < self.fps <= 1000:
            raise ValueError("FPS inválido no vídeo de entrada.")
        self.index = 0

    def next_frame(self):
        ok, frame = self.capture.read()
        if not ok or frame is None:
            return None
        timestamp = round(self.index * 1e9 / self.fps)
        self.index += 1
        return timestamp, frame


def open_reader(stack: ExitStack, source, reader_type=_LatestFrameReader):
    capture = cv2.VideoCapture(source)
    stack.callback(capture.release)
    if not capture.isOpened():
        raise RuntimeError(
            "Não foi possível abrir a câmera. Confira a fonte, o codec e as permissões."
        )
    if is_file(source):
        return VideoReader(capture)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    reader = reader_type(capture)
    reader.start()
    stack.callback(reader.stop)
    return reader


class ReferenceFrames:
    """Consume each secondary frame at most once. Never freeze stale poses."""

    def __init__(self, reader):
        self.reader = reader
        self.pending = None

    def match(self, timestamp, tolerance):
        if isinstance(self.reader, VideoReader):
            candidate = self.pending
            while candidate is None or candidate[0] < timestamp - tolerance:
                candidate = self.reader.next_frame()
                if candidate is None:
                    self.pending = None
                    return None
            while candidate[0] < timestamp:
                following = self.reader.next_frame()
                if following is None:
                    break
                if abs(following[0] - timestamp) >= timestamp - candidate[0]:
                    self.pending = following
                    return candidate
                candidate = following
        else:
            candidate = self.pending or self.reader.next_frame(timeout=0)
            if candidate is None:
                return None
        self.pending = None
        if candidate[0] > timestamp + tolerance:
            self.pending = candidate
            return None
        if candidate[0] < timestamp - tolerance:
            return None
        return candidate
