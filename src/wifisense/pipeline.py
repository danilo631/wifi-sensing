import csv
import json
import math
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from wifisense.csi import synchronize_observations
from wifisense.serial_csi import SerialCsiLogger
from wifisense.train import CsiModelPredictor, CsiPrediction
from wifisense.vision import SceneSegmenter, draw_analysis, draw_status


class _LatestFrameReader:
    def __init__(self, capture: cv2.VideoCapture) -> None:
        self.capture = capture
        self.frames: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=1)
        self.error: Exception | None = None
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
                raise RuntimeError("O stream da câmera foi interrompido.") from self.error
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
                    except queue.Empty:
                        pass
                    self.frames.put_nowait((timestamp_ns, frame))
        except Exception as error:
            self.error = error


def run_camera(
    camera_url: str,
    output_dir: str | Path | None = None,
    model_id: str | None = None,
    output_fps: float = 10,
    show_window: bool = True,
    serial_port: str | None = None,
    sync_tolerance_ms: float = 100,
    session_label: str = "ambiente",
    stop_event: threading.Event | None = None,
    on_frame: Callable[
        [np.ndarray, int, int, float | None, CsiPrediction | None],
        None,
    ]
    | None = None,
) -> Path:
    if not math.isfinite(output_fps) or output_fps <= 0:
        raise ValueError("A taxa de quadros de saída deve ser maior que zero.")
    if not math.isfinite(sync_tolerance_ms) or sync_tolerance_ms < 0:
        raise ValueError("A tolerância de sincronização não pode ser negativa.")

    if output_dir is None:
        output_dir = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    segmenter = SceneSegmenter(model_id) if model_id else SceneSegmenter()
    capture = cv2.VideoCapture(camera_url)
    if not capture.isOpened():
        capture.release()
        segmenter.close()
        raise RuntimeError(
            f"Não foi possível abrir o stream {camera_url!r}. "
            "Confira o IP, a URL e se o stream está ativo no celular."
        )
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    frame_reader = _LatestFrameReader(capture)
    frame_reader.start()

    writer = None
    csi_logger = None
    csi_predictor = None
    frame_count = 0
    recorded_frame_index = -1
    recording_start_ns: int | None = None
    previous_annotated: np.ndarray | None = None
    observations_path = output_dir / "observations.csv"

    try:
        if serial_port:
            csi_logger = SerialCsiLogger(
                serial_port,
                output_dir / "csi.csv",
            )
            csi_logger.start()
            model_path = Path("runs/models/csi_scene_model.pt")
            if model_path.is_file():
                csi_predictor = CsiModelPredictor.from_file(model_path)

        with observations_path.open("w", newline="", encoding="utf-8") as file:
            fields = [
                "frame_index",
                "timestamp_ns",
                "session_label",
                "wall_fraction",
                "points_json",
                "skeletons_json",
            ]
            observations = csv.DictWriter(file, fieldnames=fields)
            observations.writeheader()

            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if csi_logger is not None and csi_logger.error is not None:
                    raise RuntimeError(
                        f"Falha ao ler CSI da porta {serial_port}."
                    ) from csi_logger.error
                frame_item = frame_reader.next_frame()
                if frame_item is None:
                    if stop_event is not None and stop_event.is_set():
                        break
                    continue
                timestamp_ns, frame = frame_item
                matched_sample = (
                    csi_logger.nearest_sample(
                        timestamp_ns,
                        round(sync_tolerance_ms * 1_000_000),
                    )
                    if csi_logger is not None
                    else None
                )
                analysis = segmenter.analyze(
                    frame,
                    timestamp_ms=timestamp_ns // 1_000_000,
                )
                annotated = frame
                prediction = None
                csi_delta_ms = None
                if matched_sample is not None:
                    features, delta_ns = matched_sample
                    csi_delta_ms = delta_ns / 1_000_000
                    if csi_predictor is not None:
                        prediction = csi_predictor.predict(features)

                if csi_logger is not None:
                    if csi_delta_ms is None:
                        csi_status = "CSI sem amostra sincronizada"
                    else:
                        csi_status = f"CSI sincronizado | Δt {csi_delta_ms:.1f} ms"
                    if prediction is not None:
                        wall_label = "sim" if prediction.wall_visible else "não"
                        csi_status += (
                            f" | {prediction.object_label} "
                            f"{prediction.object_confidence:.0%}"
                            f" | parede {wall_label}"
                        )
                    annotated = draw_status(annotated, csi_status)
                annotated = draw_analysis(annotated, analysis)

                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_dir / "annotated.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        output_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(
                            "Não foi possível criar annotated.mp4 com o codec mp4v."
                        )
                    recording_start_ns = timestamp_ns

                if recording_start_ns is None:
                    raise RuntimeError("Não foi possível inicializar o relógio do vídeo.")
                target_frame_index = round(
                    (timestamp_ns - recording_start_ns) * output_fps / 1_000_000_000
                )
                if previous_annotated is not None:
                    while recorded_frame_index < target_frame_index - 1:
                        writer.write(previous_annotated)
                        recorded_frame_index += 1
                if target_frame_index > recorded_frame_index:
                    writer.write(annotated)
                    recorded_frame_index = target_frame_index
                previous_annotated = annotated
                observations.writerow(
                    {
                        "frame_index": frame_count,
                        "timestamp_ns": timestamp_ns,
                        "session_label": session_label,
                        "wall_fraction": f"{analysis.wall_fraction:.6f}",
                        "points_json": json.dumps(
                            [
                                {
                                    "label": point.label,
                                    "x": point.x,
                                    "y": point.y,
                                    "area_pixels": point.area_pixels,
                                }
                                for point in analysis.points
                            ],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        "skeletons_json": json.dumps(
                            [
                                [
                                    {
                                        "index": keypoint.index,
                                        "x": round(keypoint.x, 6),
                                        "y": round(keypoint.y, 6),
                                        "visibility": round(keypoint.visibility, 4),
                                    }
                                    for keypoint in skeleton.keypoints
                                ]
                                for skeleton in analysis.skeletons
                            ],
                            separators=(",", ":"),
                        ),
                    }
                )
                file.flush()
                if on_frame is not None:
                    on_frame(
                        annotated,
                        frame_count,
                        csi_logger.sample_count if csi_logger is not None else 0,
                        csi_delta_ms,
                        prediction,
                    )
                frame_count += 1

                if show_window:
                    cv2.imshow("WiFi Sensing - camera", annotated)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
    finally:
        reader_error = None
        try:
            frame_reader.stop()
        except RuntimeError as error:
            reader_error = error
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if show_window:
                cv2.destroyAllWindows()
            try:
                if csi_logger is not None:
                    csi_logger.stop()
            finally:
                segmenter.close()
        if reader_error is not None:
            raise reader_error

    if csi_logger is not None:
        if csi_logger.sample_count:
            synchronized_path = output_dir / "synchronized.csv"
            count = synchronize_observations(
                observations_path,
                output_dir / "csi.csv",
                synchronized_path,
                tolerance_ms=sync_tolerance_ms,
            )
            print(
                f"{csi_logger.sample_count} amostras CSI gravadas; "
                f"{count} quadros sincronizados."
            )
        else:
            print(
                "AVISO: nenhum pacote CSI foi recebido. Confira a rede de 2,4 GHz, "
                "a conexão do ESP32 e a porta serial."
            )
        if csi_logger.dropped_count:
            print(
                f"AVISO: o ESP32 descartou {csi_logger.dropped_count} "
                "amostras CSI por fila cheia."
            )
        if csi_logger.invalid_count:
            print(
                f"AVISO: {csi_logger.invalid_count} pacotes CSI inválidos foram "
                f"ignorados. Último erro: {csi_logger.last_invalid_error}"
            )

    return output_dir
