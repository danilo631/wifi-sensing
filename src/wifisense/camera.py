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
        self.reconnections = 0
        self.reopen = None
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
        # Never release a decoder from another thread while read() is active.
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise RuntimeError("A thread de leitura da câmera não encerrou.")

    def _recover(self):
        if self.reopen is None:
            raise RuntimeError("O stream da câmera terminou.")
        self.capture.release()
        # Back off on consecutive failures, including streams which open but
        # never return a frame. Cancellation interrupts the backoff.
        for delay in (0.2, 0.5, 1.0):
            if self._stop.wait(delay):
                return None
            try:
                self.capture = self.reopen()
                if self._stop.is_set():
                    return None
                ok, frame = self.capture.read()
                if ok and frame is not None:
                    self.reconnections += 1
                    return frame
            except (cv2.error, RuntimeError, OSError):
                pass
            self.capture.release()
        raise RuntimeError("Sem quadros após três tentativas de reconexão.")

    def _read_loop(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    success, frame = self.capture.read()
                except (cv2.error, OSError):
                    success, frame = False, None
                if not success or frame is None:
                    frame = self._recover()
                if self._stop.is_set():
                    return
                timestamp_ns = time.monotonic_ns()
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
        finally:
            self.capture.release()


class VideoReader:
    """Read every file frame on its native constant-rate timeline."""

    def __init__(self, capture):
        self.capture = capture
        self.fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(self.fps) or not 0 < self.fps <= 1000:
            raise ValueError("FPS inválido no vídeo de entrada.")
        self.index = 0
        self.origin = 0

    def next_frame(self):
        ok, frame = self.capture.read()
        if not ok or frame is None:
            return None
        timestamp = self.origin + round(self.index * 1e9 / self.fps)
        self.index += 1
        return timestamp, frame


def open_capture(source):
    if (
        isinstance(source, str)
        and "://" in source
        and cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG)
    ):
        # Timeouts are open-only parameters on the FFmpeg backend.
        try:
            capture = cv2.VideoCapture(
                source,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    3500,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    2500,
                ],
            )
        except TypeError:  # adapters implementing the single-argument API
            capture = cv2.VideoCapture(source)
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            "Não foi possível abrir a câmera. Confira a fonte, o codec e as permissões."
        )
    if not is_file(source):
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def open_reader(stack: ExitStack, source, reader_type=_LatestFrameReader):
    capture = open_capture(source)
    if is_file(source):
        stack.callback(capture.release)
        return VideoReader(capture)
    try:
        reader = reader_type(capture)
        reader.reopen = lambda: open_capture(source)
        reader.start()
    except BaseException:
        capture.release()
        raise
    stack.callback(reader.stop)
    return reader


class ReferenceFrames:
    """Consume each secondary frame at most once. Never freeze stale poses."""

    def __init__(self, reader):
        self.reader = reader
        self.pending = None

    def match(self, timestamp, tolerance):
        if isinstance(self.reader, VideoReader):
            if timestamp < self.reader.origin:
                return None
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
            candidate = self.pending
            # A previously early frame can expire before inference finishes.
            # Still try the newest one without blocking the main camera.
            if candidate is None or candidate[0] < timestamp - tolerance:
                candidate = self.reader.next_frame(timeout=0)
                self.pending = None
            if candidate is None:
                return None
        self.pending = None
        if candidate[0] > timestamp + tolerance:
            self.pending = candidate
            return None
        if candidate[0] < timestamp - tolerance:
            return None
        return candidate
