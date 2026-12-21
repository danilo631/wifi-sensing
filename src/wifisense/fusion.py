"""Keep the observed, teacher and inferred coordinate systems distinct."""

import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .pose import WINDOW, PosePredictor, encode_window, target_for
from .signal_buffer import SignalBuffer
from .vision import PoseCamera, PoseKeypoint, PoseSkeleton, draw_skeletons


def wall_box(value):
    if value == "auto":
        return value
    try:
        coords = tuple(map(float, value.split(",")))
        if all(0 <= c <= 1 for c in coords):
            if len(coords) == 4 and coords[0] < coords[2] and coords[1] < coords[3]:
                return coords
            if len(coords) == 8:
                points = np.float32(coords).reshape(4, 2)
                # Clockwise in image coordinates. Reject crossed, concave and
                # practically collinear selections before fitting a homography.
                if (
                    cv2.isContourConvex(points)
                    and cv2.contourArea(points, oriented=True) > 0.001
                ):
                    return coords
    except ValueError:
        pass
    raise ValueError(
        "Área da parede inválida. Use x1,y1,x2,y2 ou quatro cantos em sentido horário de 0 a 1."
    )


def corners(box):
    if len(box) == 8:
        return np.float32(box).reshape(4, 2)
    x, y, right, bottom = box
    return np.float32([(x, y), (right, y), (right, bottom), (x, bottom)])


def wall_outline(frame, box):
    h, w = frame.shape[:2]
    return np.rint(corners(box) * (w - 1, h - 1)).astype(np.int32)


def detect_box(mask):
    """Use the largest contiguous wall region, ignoring small detections."""
    h, w = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return None, None
    index = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    x, y, width, height, area = map(int, stats[index])
    if area < 0.1 * h * w:
        return None, None
    return (x / w, y / h, (x + width) / w, (y + height) / h), labels == index


def project(poses, box, mirror):
    matrix = cv2.getPerspectiveTransform(corners((0, 0, 1, 1)), corners(box))
    output = []
    for pose in poses:
        if not pose.keypoints:
            continue
        xy = np.float64([(1 - p.x if mirror else p.x, p.y) for p in pose.keypoints])
        mapped = cv2.perspectiveTransform(xy[None], matrix)[0].clip(0, 1)
        output.append(
            PoseSkeleton(
                tuple(
                    PoseKeypoint(p.index, float(x), float(y), p.visibility)
                    for p, (x, y) in zip(pose.keypoints, mapped)
                )
            )
        )
    return tuple(output)


def serialize(poses):
    return json.dumps(
        [[asdict(point) for point in pose.keypoints] for pose in poses],
        separators=(",", ":"),
    )


@dataclass(frozen=True)
class Projection:
    source: str
    poses: tuple[PoseSkeleton, ...]
    box: tuple | None
    mask: np.ndarray | None
    reference_time: int | None
    score: float | None
    details: dict
    originals: tuple[PoseSkeleton, ...] = ()
    aspect: float = 1.0

    def draw(self, frame):
        if self.box:
            Fusion.draw_projection(
                frame,
                self.source,
                self.poses,
                self.reference_time,
                self.score,
                self.box,
                self.mask,
            )
        elif self.source:
            cv2.putText(
                frame,
                "Sem parede para projetar",
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


@dataclass
class Fusion:
    logger: SignalBuffer | None
    detector: PoseCamera | None
    model: PosePredictor | None
    box: tuple | str | None
    mirror: bool
    role: str
    tolerance: int

    def snapshot(self, timestamp, match):
        # Snapshot the ring before heavy visual inference can evict packets.
        if self.logger is None:
            return [], None
        packets, motion = self.logger.recent_window(timestamp, self.tolerance, WINDOW)
        if self.role and self.detector:
            packets = (
                []
                if match is None
                else self.logger.recent_window(match[0], self.tolerance, WINDOW)[0]
            )
        return packets, motion

    def detect_reference(self, match):
        if self.detector is None or match is None:
            return ()
        ref_t, image = match
        return self.detector.detect(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB), ref_t // 1_000_000
        )

    def apply(
        self, frame, timestamp, analysis, match, snapshot, *, reference_poses=None
    ):
        projection = self.resolve(
            timestamp, analysis, match, snapshot, reference_poses=reference_poses
        )
        projection.draw(frame)
        return projection.details

    def resolve(self, timestamp, analysis, match, snapshot, *, reference_poses=None):
        source = "camera2" if self.detector else "wifi" if self.model else ""
        ref_t = match[0] if match is not None else None
        ref_poses = (
            self.detect_reference(match) if reference_poses is None else reference_poses
        )
        teacher_t = ref_t if self.detector else timestamp
        teacher = ref_poses if self.detector else analysis.skeletons
        packets, motion = snapshot
        vector = encode_window(packets) if self.role or self.model else None
        target = None
        if self.role and teacher_t is not None and vector is not None:
            target = target_for(self.role, teacher)
            if (
                not self.detector
                and self.role.endswith("-empty")
                and any(p.label == "person" for p in analysis.points)
            ):
                target = None

        score = None
        poses = ref_poses
        if self.model and vector is not None:
            score, poses = self.model.predict(vector)
        projected = ()
        box, mask = (
            detect_box(analysis.wall_mask) if self.box == "auto" else (self.box, None)
        )
        if box and source:
            projected = project(poses, box, self.mirror)
            if mask is not None:
                h, w = mask.shape
                clipped = [
                    PoseSkeleton(
                        tuple(
                            p
                            for p in pose.keypoints
                            if mask[round(p.y * (h - 1)), round(p.x * (w - 1))]
                        )
                    )
                    for pose in projected
                ]
                poses = tuple(
                    raw for raw, visible in zip(poses, clipped) if visible.keypoints
                )
                projected = tuple(p for p in clipped if p.keypoints)
        details = {
            "motion": motion or "",
            "reference_timestamp_ns": ref_t if ref_t is not None else "",
            "reference_skeletons_json": serialize(ref_poses)
            if ref_t is not None
            else "",
            "projection_source": source if self.box else "",
            "projected_skeletons_json": serialize(projected),
            "wifi_presence_score": "" if score is None else round(score, 5),
            "pose_session": self.role,
            "pose_csi_ns": packets[-1][0] if vector is not None else "",
            "pose_input_json": json.dumps(vector.tolist(), separators=(",", ":"))
            if target is not None
            else "",
            "pose_target_json": json.dumps(target, separators=(",", ":"))
            if target is not None
            else "",
        }

        return Projection(
            details["projection_source"],
            projected,
            box,
            mask,
            ref_t,
            score,
            details,
            poses if projected else (),
            match[1].shape[1] / match[1].shape[0] if match is not None else 1.0,
        )

    @staticmethod
    def draw_projection(frame, source, projected, ref_t, score, box, mask):
        w = frame.shape[1]
        outline = wall_outline(frame, box)
        start = tuple(map(int, outline[0]))
        if source == "camera2":
            color = (255, 225, 40)
            label = "CAM 2" if ref_t is not None else "CAM 2 | sem sincronia"
        else:
            color = (0, 170, 255)
            label = "CSI experimental"
            label += " | sem dados" if score is None else f" | {score:.0%}"
        if not projected:
            label += " | sem pose"
        cv2.polylines(frame, [outline], True, color, 1, cv2.LINE_AA)
        if mask is None:
            draw_skeletons(frame, projected, color)
        else:
            layer = frame.copy()
            draw_skeletons(layer, projected, color)
            cv2.copyTo(layer, mask.astype(np.uint8), frame)
        tx, ty = start[0], max(16, start[1] - 4)
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        tx = max(0, min(tx, w - width - 10))
        cv2.rectangle(frame, (tx, ty - 16), (tx + width + 8, ty + 4), (10, 15, 20), -1)
        cv2.putText(
            frame,
            label,
            (tx + 4, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
