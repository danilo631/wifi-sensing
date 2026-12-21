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
from wifisense.display import Display, View
from wifisense.fusion import Fusion, wall_box
from wifisense.metrics import SessionMetrics
from wifisense.pose import ROLES, PosePredictor
from wifisense.recording import Recorder
from wifisense.serial_csi import SerialCsiLogger
from wifisense.signal_buffer import CsiReplay, SignalBuffer
from wifisense.train import CsiModelPredictor, CsiPrediction
from wifisense.vision import (
    PoseCamera,
    PoseOnly,
    SceneSegmenter,
    draw_status,
)


@dataclass(frozen=True)
class FrameTiming:
    processing_ms: float
    latency_ms: float | None
    skipped_frames: int
    reconnections: int = 0
    reference_delta_ms: float | None = None


def _csi_status(delta, prediction, details):
    if delta is None:
        return "CSI sem amostra sincronizada"
    status = f"CSI sincronizado | dt {delta:.1f} ms"
    if prediction is not None:
        wall = "sim" if prediction.wall_visible else "nao"
        status += f" | {prediction.object_label} {prediction.object_confidence:.0%} | parede {wall}"
    if details["motion"]:
        status += " | " + details["motion"]
    if details.get("rhythm_cpm"):
        status += f" | sinal {details['rhythm_cpm']:.0f} ciclos/min"
    return status


@dataclass
class FrameProcessor:
    """Snapshot sensor data before dispatching vision work, then render once."""

    segmenter: SceneSegmenter | PoseOnly
    fusion: Fusion
    signal: SignalBuffer | None
    reference: ReferenceFrames | None
    worker: ThreadPoolExecutor | None
    predictor: CsiModelPredictor | None
    display: Display
    rhythm: bool

    def process(self, timestamp, frame, view):
        tolerance = self.fusion.tolerance
        match = self.reference.match(timestamp, tolerance) if self.reference else None
        job = (
            self.worker.submit(self.fusion.detect_reference, match)
            if self.worker and match is not None
            else None
        )
        snapshot = self.fusion.snapshot(timestamp, match)
        current = None
        matched = None
        if self.signal is not None:
            matched = self.signal.nearest_sample(timestamp, tolerance)
            if self.rhythm or view.mode != "classic":
                current = self.signal.current(timestamp, tolerance)
        analysis = self.segmenter.analyze(frame, timestamp_ms=timestamp // 1_000_000)
        projected = self.fusion.resolve(
            timestamp,
            analysis,
            match,
            snapshot,
            reference_poses=job.result() if job is not None else (),
        )
        details = projected.details
        details["reference_delta_ms"] = (
            round((match[0] - timestamp) / 1e6, 3) if match is not None else None
        )
        prediction, delta = None, None
        if matched is not None:
            features, delta_ns = matched
            delta = delta_ns / 1_000_000
            if self.predictor is not None:
                prediction = self.predictor.predict(features)
        details["capture_csi_delta_ms"] = round(delta, 3) if delta is not None else None
        if current and current.rhythm:
            cycles = current.rhythm.cycles_per_min
            details["rhythm_state"] = current.rhythm.state
            details["rhythm_cpm"] = cycles if cycles is not None else ""
        image = self.display.render(
            frame,
            timestamp,
            analysis,
            projected,
            view,
            current,
            self.signal is not None,
        )
        if self.signal is not None and view.mode == "classic":
            image = draw_status(image, _csi_status(delta, prediction, details))
        return image, analysis, details, delta, prediction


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
    reference_offset_ms: float = 0,
    save_video: bool = True,
    projection_box: str | None = None,
    mirror: bool = False,
    pose_session: str = "",
    pose_model: str | Path | None = None,
    low_latency: bool = False,
    pose_only: bool = False,
    csi_csv: str | Path | None = None,
    video_start_ns: int | None = None,
    rhythm: bool = False,
    view: str = "classic",
    angle: int = 25,
    on_occlusion: bool = False,
    get_view: Callable[[], View] | None = None,
    baudrate: int = 921600,
    on_timing: Callable[[FrameTiming], None] | None = None,
    on_stall: Callable[[], None] | None = None,
) -> Path:
    current_view = View(view, angle)
    source = camera_source(camera_url)
    secondary = (
        camera_source(reference_camera) if reference_camera is not None else None
    )
    if secondary is not None:
        if secondary == source:
            raise ValueError("Escolha duas câmeras diferentes.")
        if is_file(source) != is_file(secondary):
            raise ValueError("Use duas fontes ao vivo ou dois vídeos.")
    if not math.isfinite(reference_offset_ms) or abs(reference_offset_ms) > 86_400_000:
        raise ValueError(
            "Use um deslocamento finito da câmera 2 de até 24 horas em ms."
        )
    if reference_offset_ms and (secondary is None or not is_file(source)):
        raise ValueError("O deslocamento da câmera 2 requer dois vídeos locais.")
    if is_file(source) and serial_port:
        raise ValueError("O CSI serial ao vivo requer uma câmera ao vivo.")
    if csi_csv and (not is_file(source) or serial_port):
        raise ValueError("Use CSV CSI apenas com vídeo local e sem porta serial.")
    if video_start_ns is not None and (not csi_csv or video_start_ns < 0):
        raise ValueError("O início do vídeo requer CSV CSI e tempo não negativo.")
    if pose_only and projection_box == "auto":
        raise ValueError("No modo só pose, indique manualmente os limites da parede.")
    if pose_only and model_id:
        raise ValueError("O modelo de segmentação é incompatível com o modo só pose.")
    has_signal = bool(csi_csv or serial_port)
    if rhythm and not has_signal:
        raise ValueError("A análise de oscilações requer CSI serial ou CSV.")
    if pose_session and (pose_session not in ROLES or not has_signal or pose_model):
        raise ValueError(
            "Sessão de pose requer ESP32 ou CSV e captura sem modelo de pose."
        )
    if pose_model and (not has_signal or secondary is not None or not projection_box):
        raise ValueError(
            "Inferência de pose requer CSI do ESP32 ou CSV, área de projeção e câmera principal apenas."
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
        for name in (
            "observations.csv",
            "csi.csv",
            "annotated.mp4",
            "synchronized.csv",
            "session.json",
        )
    ):
        raise ValueError(
            "Escolha uma nova pasta de saída para não sobrescrever a captura."
        )
    pose_predictor = PosePredictor(pose_model) if pose_model else None
    csi_logger = None
    replay = None
    csi_predictor = None
    metrics = SessionMetrics(
        reference_offset_ms if secondary is not None else None,
        "csv" if csi_csv else "serial" if serial_port else None,
    )
    frame_count = 0
    observations_path = output_dir / "observations.csv"

    with ExitStack() as stack:
        model_args = {"model_id": model_id} if model_id else {}
        if low_latency and not is_file(source):
            model_args["low_latency"] = True
        if csi_csv:
            replay = CsiReplay(csi_csv, video_start_ns)
            stack.callback(replay.close)
        segmenter = PoseOnly() if pose_only else SceneSegmenter(**model_args)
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
            csi_logger.rhythm_enabled = rhythm
            csi_logger.start()
            stack.callback(csi_logger.stop)
        if replay is not None:
            replay.rhythm_enabled = rhythm
            frame_reader.origin = replay.origin
        if reference and isinstance(frame_reader, VideoReader):
            reference.reader.origin = frame_reader.origin + round(
                reference_offset_ms * 1e6
            )
        signal = replay or csi_logger
        if signal is not None:
            model_path = Path("runs/models/csi_scene_model.pt")
            if model_path.is_file():
                csi_predictor = CsiModelPredictor.from_file(model_path)

        tolerance = round(sync_tolerance_ms * 1_000_000)
        fusion = Fusion(
            signal, ref_pose, pose_predictor, box, mirror, pose_session, tolerance
        )
        processor = FrameProcessor(
            segmenter,
            fusion,
            signal,
            reference,
            ref_worker,
            csi_predictor,
            Display(pose_only, on_occlusion),
            rhythm,
        )
        with Recorder(
            output_dir, output_fps, session_label, save_video=save_video
        ) as recorder:
            last_frame = time.monotonic()
            warned = False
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
                    if not warned and time.monotonic() - last_frame >= 1:
                        warned = True
                        if on_stall is not None:
                            on_stall()
                        if show_window:
                            blank = np.zeros((360, 640, 3), np.uint8)
                            cv2.imshow(
                                "WiFi Sensing - camera",
                                draw_status(blank, "Aguardando camera..."),
                            )
                    if show_window and cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                    continue
                last_frame = time.monotonic()
                warned = False
                started = time.monotonic_ns()
                timestamp_ns, frame = frame_item
                skipped = getattr(frame_reader, "skipped_frames", 0)
                if replay is not None:
                    replay.advance(timestamp_ns)
                if get_view is not None:
                    current_view = get_view()
                annotated, analysis, details, csi_delta_ms, prediction = (
                    processor.process(timestamp_ns, frame, current_view)
                )
                ready = time.monotonic_ns()
                timing = FrameTiming(
                    round((ready - started) / 1e6, 3),
                    None
                    if isinstance(frame_reader, VideoReader)
                    else round((ready - timestamp_ns) / 1e6, 3),
                    skipped,
                    getattr(frame_reader, "reconnections", 0)
                    + (
                        getattr(reference.reader, "reconnections", 0)
                        if reference
                        else 0
                    ),
                    details["reference_delta_ms"],
                )
                metrics.update(timestamp_ns, analysis, details, timing, csi_delta_ms)
                details.update(
                    processing_ms=timing.processing_ms,
                    latency_ms=timing.latency_ms,
                    skipped_frames=timing.skipped_frames,
                    reconnections=timing.reconnections,
                    csi_source=metrics.csi_source or "",
                )
                recorder.submit(annotated, timestamp_ns, frame_count, analysis, details)
                if on_timing is not None:
                    on_timing(timing)
                if on_frame is not None:
                    on_frame(
                        annotated.copy(),
                        frame_count,
                        signal.sample_count if signal is not None else 0,
                        csi_delta_ms,
                        prediction,
                    )
                frame_count += 1

                if show_window:
                    cv2.imshow("WiFi Sensing - camera", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    current_view = current_view.key(key)
        if not frame_count and isinstance(frame_reader, VideoReader):
            raise ValueError("O vídeo não forneceu nenhum quadro.")

    count = 0
    if signal is not None and (signal.sample_count or replay is not None):
        count = synchronize_observations(
            observations_path,
            csi_csv or output_dir / "csi.csv",
            output_dir / "synchronized.csv",
            tolerance_ms=sync_tolerance_ms,
        )
        print(
            f"{signal.sample_count} amostras CSI processadas, {count} quadros sincronizados."
        )
    elif csi_logger is not None:
        print(
            "AVISO: nenhum pacote CSI foi recebido. Confira a rede de 2,4 GHz, "
            "a conexão do ESP32 e a porta serial."
        )
    if csi_logger is not None:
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

    metrics.save(output_dir, save_video, count, sync_tolerance_ms)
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
