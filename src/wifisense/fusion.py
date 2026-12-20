"""Keep the observed, teacher and inferred coordinate systems distinct."""

import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .pose import WINDOW, PosePredictor, encode_window, target_for
from .serial_csi import SerialCsiLogger
from .vision import PoseCamera, PoseKeypoint, PoseSkeleton, draw_skeletons


def wall_box(value):
    if value == "auto":
        return value
    try:
        x, y, right, bottom = map(float, value.split(","))
        if 0 <= x < right <= 1 and 0 <= y < bottom <= 1:
            return x, y, right, bottom
    except ValueError:
        pass
    raise ValueError("Área da parede inválida. Use x1,y1,x2,y2 de 0 a 1.")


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
    x, y, right, bottom = box
    return tuple(
        PoseSkeleton(
            tuple(
                PoseKeypoint(
                    p.index,
                    x + (1 - p.x if mirror else p.x) * (right - x),
                    y + p.y * (bottom - y),
                    p.visibility,
                )
                for p in skeleton.keypoints
            )
        )
        for skeleton in poses
    )


def serialize(poses):
    return json.dumps(
        [[asdict(point) for point in pose.keypoints] for pose in poses],
        separators=(",", ":"),
    )


@dataclass
class Fusion:
    logger: SerialCsiLogger | None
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
                projected = tuple(p for p in clipped if p.keypoints)
            self.draw_projection(frame, source, projected, ref_t, score, box, mask)
        elif self.box == "auto":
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
        return {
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

    @staticmethod
    def draw_projection(frame, source, projected, ref_t, score, box, mask):
        h, w = frame.shape[:2]
        x, y, right, bottom = box
        start = round(x * (w - 1)), round(y * (h - 1))
        end = round(right * (w - 1)), round(bottom * (h - 1))
        if source == "camera2":
            color = (255, 225, 40)
            label = "CAM 2" if ref_t is not None else "CAM 2 | sem sincronia"
        else:
            color = (0, 170, 255)
            label = "CSI experimental"
            label += " | sem dados" if score is None else f" | {score:.0%}"
        if not projected:
            label += " | sem pose"
        cv2.rectangle(frame, start, end, color, 1)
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
