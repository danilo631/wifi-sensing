import asyncio
import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from wifisense.camera import (
    ReferenceFrames,
    VideoReader,
    _LatestFrameReader,
    camera_source,
    is_file,
    open_reader,
)
from wifisense.csi import synchronize_observations
from wifisense.fusion import Fusion, wall_box
from wifisense.pose import ROLES, PosePredictor
from wifisense.recording import Recorder
from wifisense.serial_csi import SerialCsiLogger
from wifisense.train import CsiModelPredictor, CsiPrediction
from wifisense.vision import PoseCamera, SceneSegmenter, draw_analysis, draw_status


@dataclass(frozen=True)
class FrameTiming:
    processing_ms: float
    latency_ms: float | None
    skipped_frames: int


def run_camera(
    camera_url: str | int,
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
    *,
    reference_camera: str | int | None = None,
    projection_box: str | None = None,
    mirror: bool = False,
    pose_session: str = "",
    pose_model: str | Path | None = None,
    low_latency: bool = False,
    baudrate: int = 921600,
    on_timing: Callable[[FrameTiming], None] | None = None,
) -> Path:
    source = camera_source(camera_url)
    secondary = (
        camera_source(reference_camera) if reference_camera is not None else None
    )
    if secondary is not None:
        if secondary == source:
            raise ValueError("Escolha duas câmeras diferentes.")
        if is_file(source) != is_file(secondary):
            raise ValueError("Use duas fontes ao vivo ou dois vídeos.")
    if is_file(source) and serial_port:
        raise ValueError("O CSI serial ao vivo requer uma câmera ao vivo.")
    if pose_session and (pose_session not in ROLES or not serial_port or pose_model):
        raise ValueError("Sessão de pose requer ESP32 e captura sem modelo de pose.")
    if pose_model and (not serial_port or secondary is not None or not projection_box):
        raise ValueError(
            "Inferência de pose requer ESP32, área de projeção e câmera principal apenas."
        )
    if projection_box and secondary is None and not pose_model:
        raise ValueError("A projeção requer câmera de referência ou modelo de pose.")
    box = wall_box(projection_box) if projection_box else None
    if not math.isfinite(output_fps) or output_fps <= 0:
        raise ValueError("A taxa de quadros de saída deve ser maior que zero.")
    if not math.isfinite(sync_tolerance_ms) or sync_tolerance_ms < 0:
        raise ValueError("A tolerância de sincronização não pode ser negativa.")

    if output_dir is None:
        output_dir = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if any(
        (output_dir / name).exists()
        for name in ("observations.csv", "csi.csv", "annotated.mp4", "synchronized.csv")
    ):
        raise ValueError(
            "Escolha uma nova pasta de saída para não sobrescrever a captura."
        )
    pose_predictor = PosePredictor(pose_model) if pose_model else None
    csi_logger = None
    csi_predictor = None
    frame_count = 0
    observations_path = output_dir / "observations.csv"

    with ExitStack() as stack:
        model_args = {"model_id": model_id} if model_id else {}
        if low_latency and not is_file(source):
            model_args["low_latency"] = True
        segmenter = SceneSegmenter(**model_args)
        stack.callback(segmenter.close)
        ref_pose = None
        reference = None
        ref_worker = None
        if secondary is not None:
            ref_pose = PoseCamera()
            stack.callback(ref_pose.close)
            ref_worker = stack.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="reference-pose")
            )
            reference = ReferenceFrames(open_reader(stack, secondary))
        frame_reader = open_reader(stack, source, _LatestFrameReader)
        if show_window:
            stack.callback(cv2.destroyAllWindows)
        if serial_port:
            csi_logger = SerialCsiLogger(
                serial_port,
                output_dir / "csi.csv",
                baudrate=baudrate,
            )
            csi_logger.start()
            stack.callback(csi_logger.stop)
            model_path = Path("runs/models/csi_scene_model.pt")
            if model_path.is_file():
                csi_predictor = CsiModelPredictor.from_file(model_path)

        tolerance = round(sync_tolerance_ms * 1_000_000)
        fusion = Fusion(
            csi_logger, ref_pose, pose_predictor, box, mirror, pose_session, tolerance
        )
        with Recorder(output_dir, output_fps, session_label) as recorder:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if csi_logger is not None and csi_logger.error is not None:
                    raise RuntimeError(
                        f"Falha ao ler CSI da porta {serial_port}."
                    ) from csi_logger.error
                # If storage is slow, wait before selecting the newest live frame.
                recorder.wait_for_capacity()
                frame_item = frame_reader.next_frame()
                if frame_item is None:
                    if isinstance(frame_reader, VideoReader):
                        break
                    if stop_event is not None and stop_event.is_set():
                        break
                    continue
                started = time.monotonic_ns()
                timestamp_ns, frame = frame_item
                skipped = getattr(frame_reader, "skipped_frames", 0)
                matched_sample = (
                    csi_logger.nearest_sample(
                        timestamp_ns,
                        tolerance,
                    )
                    if csi_logger is not None
                    else None
                )
                paired = reference.match(timestamp_ns, tolerance) if reference else None
                ref_job = (
                    ref_worker.submit(fusion.detect_reference, paired)
                    if ref_worker is not None and paired is not None
                    else None
                )
                snapshot = fusion.snapshot(timestamp_ns, paired)
                analysis = segmenter.analyze(
                    frame,
                    timestamp_ms=timestamp_ns // 1_000_000,
                )
                annotated = draw_analysis(frame, analysis)
                details = fusion.apply(
                    annotated,
                    timestamp_ns,
                    analysis,
                    paired,
                    snapshot,
                    reference_poses=ref_job.result() if ref_job is not None else (),
                )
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
                        csi_status = f"CSI sincronizado | dt {csi_delta_ms:.1f} ms"
                    if prediction is not None:
                        wall_label = "sim" if prediction.wall_visible else "não"
                        csi_status += (
                            f" | {prediction.object_label} "
                            f"{prediction.object_confidence:.0%}"
                            f" | parede {wall_label}"
                        )
                    if details["motion"]:
                        csi_status += " | " + details["motion"]
                    annotated = draw_status(annotated, csi_status)

                ready = time.monotonic_ns()
                timing = FrameTiming(
                    round((ready - started) / 1e6, 3),
                    None
                    if isinstance(frame_reader, VideoReader)
                    else round((ready - timestamp_ns) / 1e6, 3),
                    skipped,
                )
                details.update(
                    processing_ms=timing.processing_ms,
                    latency_ms=timing.latency_ms,
                    skipped_frames=timing.skipped_frames,
                )
                recorder.submit(annotated, timestamp_ns, frame_count, analysis, details)
                if on_timing is not None:
                    on_timing(timing)
                if on_frame is not None:
                    on_frame(
                        annotated.copy(),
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
        if not frame_count and isinstance(frame_reader, VideoReader):
            raise ValueError("O vídeo não forneceu nenhum quadro.")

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


async def run_camera_async(
    camera_url: str | int, *, stop_event=None, **options
) -> Path:
    """Run capture without blocking the event loop. Callbacks run in the capture thread."""
    stop = stop_event if stop_event is not None else threading.Event()
    options.setdefault("show_window", False)
    task = asyncio.create_task(
        asyncio.to_thread(run_camera, camera_url, stop_event=stop, **options)
    )
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.shield(task)
        raise
