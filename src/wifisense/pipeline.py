import csv
import json
import math
import threading
from collections.abc import Callable
from contextlib import ExitStack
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
from wifisense.serial_csi import SerialCsiLogger
from wifisense.train import CsiModelPredictor, CsiPrediction
from wifisense.vision import PoseCamera, SceneSegmenter, draw_analysis, draw_status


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
    writer = None
    csi_logger = None
    csi_predictor = None
    frame_count = 0
    recorded_frame_index = -1
    recording_start_ns: int | None = None
    previous_annotated: np.ndarray | None = None
    observations_path = output_dir / "observations.csv"

    with ExitStack() as stack:
        segmenter = SceneSegmenter(model_id) if model_id else SceneSegmenter()
        stack.callback(segmenter.close)
        ref_pose = None
        reference = None
        if secondary is not None:
            ref_pose = PoseCamera()
            stack.callback(ref_pose.close)
            reference = ReferenceFrames(open_reader(stack, secondary))
        frame_reader = open_reader(stack, source, _LatestFrameReader)
        if show_window:
            stack.callback(cv2.destroyAllWindows)
        if serial_port:
            csi_logger = SerialCsiLogger(
                serial_port,
                output_dir / "csi.csv",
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
        with observations_path.open("w", newline="", encoding="utf-8") as file:
            fields = [
                "frame_index",
                "timestamp_ns",
                "session_label",
                "wall_fraction",
                "points_json",
                "skeletons_json",
                "motion",
                "reference_timestamp_ns",
                "reference_skeletons_json",
                "projection_source",
                "projected_skeletons_json",
                "wifi_presence_score",
                "pose_session",
                "pose_csi_ns",
                "pose_input_json",
                "pose_target_json",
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
                    if isinstance(frame_reader, VideoReader):
                        break
                    if stop_event is not None and stop_event.is_set():
                        break
                    continue
                timestamp_ns, frame = frame_item
                matched_sample = (
                    csi_logger.nearest_sample(
                        timestamp_ns,
                        tolerance,
                    )
                    if csi_logger is not None
                    else None
                )
                paired = reference.match(timestamp_ns, tolerance) if reference else None
                snapshot = fusion.snapshot(timestamp_ns, paired)
                analysis = segmenter.analyze(
                    frame,
                    timestamp_ms=timestamp_ns // 1_000_000,
                )
                annotated = draw_analysis(frame, analysis)
                details = fusion.apply(
                    annotated, timestamp_ns, analysis, paired, snapshot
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

                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_dir / "annotated.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        output_fps,
                        (width, height),
                    )
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise RuntimeError(
                            "Não foi possível criar annotated.mp4 com o codec mp4v."
                        )
                    recording_start_ns = timestamp_ns

                if recording_start_ns is None:
                    raise RuntimeError(
                        "Não foi possível inicializar o relógio do vídeo."
                    )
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
                        **details,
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
