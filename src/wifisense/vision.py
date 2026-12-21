import hashlib
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
POSE_MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
POSE_VISIBILITY_THRESHOLD = 0.5

POSE_CONNECTIONS = (
    (0, 2),
    (2, 7),
    (0, 5),
    (5, 8),
    (9, 10),
    (15, 17),
    (15, 19),
    (17, 19),
    (15, 21),
    (16, 18),
    (16, 20),
    (18, 20),
    (16, 22),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
    (27, 29),
    (29, 31),
    (28, 30),
    (30, 32),
)

_NON_OBJECT_LABELS = {
    "building",
    "ceiling",
    "cloud",
    "earth",
    "field",
    "floor",
    "grass",
    "hill",
    "land",
    "lake",
    "mountain",
    "plant",
    "road",
    "rock",
    "sand",
    "sea",
    "sidewalk",
    "sky",
    "snow",
    "tree",
    "wall",
    "water",
}


@dataclass(frozen=True)
class ObjectPoint:
    label: str
    x: int
    y: int
    area_pixels: int


@dataclass(frozen=True)
class PoseKeypoint:
    index: int
    x: float
    y: float
    visibility: float
    z: float | None = None  # relative to hips, in units of image width


@dataclass(frozen=True)
class PoseSkeleton:
    keypoints: tuple[PoseKeypoint, ...]


@dataclass(frozen=True)
class SceneAnalysis:
    wall_mask: np.ndarray
    wall_fraction: float
    points: list[ObjectPoint]
    skeletons: tuple[PoseSkeleton, ...] = field(default_factory=tuple)
    # Age of the *displayed* semantics, independent of the current pose.
    segmentation_age_ms: int | None = 0
    # Only the recorder can wait for this frame's labels in fast mode.
    segmentation_job: Future | None = field(default=None, repr=False, compare=False)


def _pose_model_path() -> Path:
    path = Path.home() / ".cache" / "wifisense" / "pose_landmarker_lite.task"
    if path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != POSE_MODEL_SHA256:
            raise ValueError(f"Hash inválido no modelo de pose local: {path}.")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".task.tmp")
    digest = hashlib.sha256()
    try:
        with (
            urllib.request.urlopen(POSE_MODEL_URL, timeout=30) as response,
            temporary_path.open("wb") as model_file,
        ):
            while chunk := response.read(64 * 1024):
                model_file.write(chunk)
                digest.update(chunk)
    except (OSError, urllib.error.URLError) as error:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Não foi possível baixar o modelo local de pose do MediaPipe."
        ) from error

    if digest.hexdigest() != POSE_MODEL_SHA256:
        temporary_path.unlink(missing_ok=True)
        raise ValueError("O SHA-256 do modelo de pose baixado não confere.")

    temporary_path.replace(path)
    return path


class PoseCamera:
    def __init__(self, pose_model_path=None):
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(pose_model_path or _pose_model_path())
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=3,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.pose_landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(
            options
        )
        self._last_pose_timestamp_ms: int | None = None

    def detect(
        self, frame_rgb: np.ndarray, timestamp_ms: int | None
    ) -> tuple[PoseSkeleton, ...]:
        if timestamp_ms is None:
            timestamp_ms = time.monotonic_ns() // 1_000_000
        if (
            self._last_pose_timestamp_ms is not None
            and timestamp_ms <= self._last_pose_timestamp_ms
        ):
            timestamp_ms = self._last_pose_timestamp_ms + 1
        self._last_pose_timestamp_ms = timestamp_ms
        pose_result = self.pose_landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb),
            timestamp_ms,
        )
        skeletons = []
        for pose in pose_result.pose_landmarks:
            keypoints = tuple(
                PoseKeypoint(
                    index=index,
                    x=min(1.0, max(0.0, float(landmark.x))),
                    y=min(1.0, max(0.0, float(landmark.y))),
                    visibility=float(landmark.visibility),
                    z=float(landmark.z) if landmark.z is not None else None,
                )
                for index, landmark in enumerate(pose)
                if float(landmark.visibility) >= POSE_VISIBILITY_THRESHOLD
            )
            if keypoints:
                skeletons.append(PoseSkeleton(keypoints))

        return tuple(skeletons)

    def close(self):
        self.pose_landmarker.close()


class PoseOnly:
    """Skip SegFormer entirely. No synthetic labels go into training data."""

    def __init__(self):
        self.pose = PoseCamera()

    def analyze(self, frame_bgr, timestamp_ms=None):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        poses = self.pose.detect(rgb, timestamp_ms)
        return SceneAnalysis(np.zeros(rgb.shape[:2], np.uint8), 0.0, [], poses, None)

    def close(self):
        self.pose.close()


class SceneSegmenter:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        pose_model_path: str | Path | None = None,
        *,
        low_latency: bool = False,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        if self.device.type == "cpu":
            torch.set_num_threads(min(2, torch.get_num_threads()))
            self.processor.size = {"height": 320, "width": 320}
        if low_latency:
            self.processor.size = {"height": 224, "width": 224}
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            model_id,
            use_safetensors=True,
        ).to(self.device)
        self.model.eval()
        if self.device.type == "cpu":
            self.model.to(memory_format=torch.channels_last)

        self.labels = {
            int(class_id): str(label).strip().lower()
            for class_id, label in self.model.config.id2label.items()
        }
        wall_ids = [
            class_id for class_id, label in self.labels.items() if label == "wall"
        ]
        if not wall_ids:
            raise ValueError(f"O modelo {model_id!r} não contém a classe 'wall'.")
        self.wall_id = wall_ids[0]
        self.pose = PoseCamera(pose_model_path)
        self.low_latency = low_latency
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision")
        self._pending = None
        self._latest = None
        self._submitted_ms = None

    def analyze(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> SceneAnalysis:
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("O quadro recebido está vazio.")

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if timestamp_ms is None:
            timestamp_ms = time.monotonic_ns() // 1_000_000
        if self.low_latency:
            return self._fast_analysis(frame_rgb, timestamp_ms)
        pose_result = self.worker.submit(self.pose.detect, frame_rgb, timestamp_ms)
        mask, fraction, points = self._segment(frame_rgb)
        return SceneAnalysis(mask, fraction, points, pose_result.result())

    def _fast_analysis(self, rgb, timestamp_ms):
        # At most one segmentation runs. Never queue video behind a slow model.
        if self._pending is not None and self._pending.done():
            self._latest = self._submitted_ms, self._pending.result()
            self._pending = None
        job = None
        if self._pending is None and (
            self._submitted_ms is None or timestamp_ms - self._submitted_ms >= 200
        ):
            self._submitted_ms = timestamp_ms
            job = self._pending = self.worker.submit(self._segment, rgb)
        poses = self.pose.detect(rgb, timestamp_ms)
        if self._latest is not None:
            last_ms, (mask, fraction, points) = self._latest
            age = timestamp_ms - last_ms
            if 0 < age <= 350 and mask.shape == rgb.shape[:2]:
                # Current pose is authoritative for people, even on a cached background.
                objects = [p for p in points if p.label != "person"]
                return SceneAnalysis(mask, fraction, objects, poses, age, job)
        return SceneAnalysis(
            np.zeros(rgb.shape[:2], np.uint8), 0.0, [], poses, None, job
        )

    def _segment(self, frame_rgb):
        inputs = self.processor(images=frame_rgb, return_tensors="pt")
        inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            labels = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        frame_height, frame_width = frame_rgb.shape[:2]
        small_height, small_width = labels.shape
        wall_small = (labels == self.wall_id).astype(np.uint8)
        wall_mask = cv2.resize(
            wall_small,
            (frame_width, frame_height),
            interpolation=cv2.INTER_NEAREST,
        )
        wall_fraction = float(wall_small.mean())
        min_component_area = max(2, int(labels.size * 0.001))
        points = []

        for class_id in np.unique(labels):
            class_id = int(class_id)
            label = self.labels.get(class_id, f"class_{class_id}")
            if class_id == self.wall_id or label in _NON_OBJECT_LABELS:
                continue

            binary = (labels == class_id).astype(np.uint8)
            component_count, _, stats, centroids = cv2.connectedComponentsWithStats(
                binary,
                connectivity=8,
            )
            for component_id in range(1, component_count):
                area = int(stats[component_id, cv2.CC_STAT_AREA])
                if area < min_component_area:
                    continue
                center_x, center_y = centroids[component_id]
                points.append(
                    ObjectPoint(
                        label=label,
                        x=min(
                            frame_width - 1,
                            round(center_x * frame_width / small_width),
                        ),
                        y=min(
                            frame_height - 1,
                            round(center_y * frame_height / small_height),
                        ),
                        area_pixels=round(
                            area * frame_width * frame_height / labels.size
                        ),
                    )
                )

        return wall_mask, wall_fraction, points

    def close(self) -> None:
        self.worker.shutdown()
        self.pose.close()
        if self._pending is not None:
            self._pending.result()


def draw_skeletons(annotated, skeletons, color):
    frame_height, frame_width = annotated.shape[:2]
    for skeleton in skeletons:
        visible = {
            keypoint.index: keypoint
            for keypoint in skeleton.keypoints
            if keypoint.visibility >= POSE_VISIBILITY_THRESHOLD
        }
        coordinates = {
            index: (
                round(keypoint.x * (frame_width - 1)),
                round(keypoint.y * (frame_height - 1)),
            )
            for index, keypoint in visible.items()
        }
        for start, end in POSE_CONNECTIONS:
            if start in coordinates and end in coordinates:
                cv2.line(
                    annotated,
                    coordinates[start],
                    coordinates[end],
                    color,
                    2,
                    cv2.LINE_AA,
                )
        for coordinate in coordinates.values():
            cv2.circle(annotated, coordinate, 3, color, -1)


def draw_analysis(
    frame_bgr: np.ndarray, analysis: SceneAnalysis, *, pose_only=False
) -> np.ndarray:
    wall_layer = np.zeros_like(frame_bgr)
    wall_layer[analysis.wall_mask > 0] = (220, 40, 180)
    annotated = cv2.addWeighted(frame_bgr, 0.78, wall_layer, 0.22, 0)
    draw_skeletons(annotated, analysis.skeletons, (0, 255, 0))

    for point in analysis.points:
        is_person = point.label == "person"
        color = (0, 0, 255) if is_person else (0, 220, 255)
        label = "Pessoa" if is_person else point.label
        cv2.circle(annotated, (point.x, point.y), 7 if is_person else 5, color, -1)
        if is_person:
            cv2.circle(annotated, (point.x, point.y), 2, (255, 255, 255), -1)
        cv2.putText(
            annotated,
            label,
            (point.x + 7, point.y - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    scene_text = (
        f"Parede: {analysis.wall_fraction:.0%} | pontos: {len(analysis.points)}"
    )
    if pose_only:
        scene_text = "Somente pose"
    elif analysis.segmentation_age_ms is None:
        scene_text = "Cena pendente"
    elif analysis.segmentation_age_ms:
        scene_text += f" | cena {analysis.segmentation_age_ms} ms"
    cv2.putText(
        annotated,
        f"Pessoas: {len(analysis.skeletons)} | {scene_text}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def draw_status(frame_bgr: np.ndarray, text: str) -> np.ndarray:
    annotated = frame_bgr.copy()
    height, width = annotated.shape[:2]
    top = max(0, height - min(32, height // 3))
    cv2.rectangle(annotated, (0, top), (width, height), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        text,
        (10, max(18, height - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated
