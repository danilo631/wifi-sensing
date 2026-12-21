"""Ordered, bounded MP4 and CSV recording outside the inference thread."""

import csv
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .vision import SceneAnalysis


class Recorder:
    """Keep up to three frames in flight. Never discard a supervised example."""

    def __init__(self, directory: Path, fps: float, label: str, *, save_video=True):
        self.directory = directory
        self.fps = fps
        self.label = label
        self.pending = deque()
        self.video = None
        self.save_video = save_video
        self.previous = None
        self.reconnections = 0
        self.failed = False
        self.index = -1
        self.fields = (
            "frame_index",
            "timestamp_ns",
            "session_label",
            "wall_fraction",
            "points_json",
            "skeletons_json",
            "motion",
            "reference_timestamp_ns",
            "reference_delta_ms",
            "capture_csi_delta_ms",
            "reference_skeletons_json",
            "projection_source",
            "projected_skeletons_json",
            "wifi_presence_score",
            "pose_session",
            "pose_csi_ns",
            "pose_input_json",
            "pose_target_json",
            "processing_ms",
            "latency_ms",
            "skipped_frames",
            "segmentation_age_ms",
            "reconnections",
            "csi_source",
            "rhythm_state",
            "rhythm_cpm",
            "view",
            "view_angle",
            "projection_visible",
            "tracks_json",
        )

    def __enter__(self):
        self.file = (self.directory / "observations.csv").open(
            "x", newline="", encoding="utf-8"
        )
        try:
            self.observations = csv.DictWriter(self.file, fieldnames=self.fields)
            self.observations.writeheader()
            self.worker = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="recorder"
            )
        except BaseException:
            self.file.close()
            raise
        return self

    def wait_for_capacity(self):
        # Check errors even if the queue never fills up. A full queue slows
        # inference, while live readers continue replacing unprocessed frames.
        while self.pending and (len(self.pending) >= 3 or self.pending[0].done()):
            self.pending.popleft().result()

    def submit(self, frame, timestamp, number, analysis, details):
        self.wait_for_capacity()
        self.pending.append(
            self.worker.submit(
                self._record,
                frame if self.save_video else None,
                timestamp,
                number,
                analysis,
                details,
            )
        )

    def _record(self, *args):
        # A failed record invalidates the remainder of this ordered stream.
        if self.failed:
            return
        try:
            self._write(*args)
        except BaseException:
            self.failed = True
            raise

    def _write_video(self, frame, timestamp, details):
        size = frame.shape[1], frame.shape[0]
        if self.video is None:
            self.size = size
            self.video = cv2.VideoWriter(
                str(self.directory / "annotated.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                size,
            )
            if not self.video.isOpened():
                raise RuntimeError(
                    "Não foi possível criar annotated.mp4 com o codec mp4v."
                )
            self.start = timestamp
        elif size != self.size:
            raise ValueError("A resolução da câmera mudou durante a gravação.")

        target = round((timestamp - self.start) * self.fps / 1e9)
        # Signal a discontinuity instead of freezing an old skeleton across
        # a camera outage. Preserve the MP4 timeline for subsequent replay.
        if details.get("reconnections", 0) > self.reconnections:
            self.reconnections = details["reconnections"]
            self.previous = np.zeros_like(frame)
            cv2.putText(
                self.previous,
                "Reconectando",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
        while self.index < target - 1:
            self.video.write(self.previous)
            self.index += 1
        if target > self.index:
            self.video.write(frame)
            self.index = target
        self.previous = frame

    def _write(self, frame, timestamp, number, analysis: SceneAnalysis, details):
        if self.save_video:
            self._write_video(frame, timestamp, details)
        # Never pair old display labels with fresh CSI. For scheduled frames
        # wait only here, on the recorder, for the corresponding inference.
        fraction = ""
        points = []
        if analysis.segmentation_job is not None:
            _, value, points = analysis.segmentation_job.result()
            fraction = f"{value:.6f}"
        elif analysis.segmentation_age_ms == 0:
            fraction = f"{analysis.wall_fraction:.6f}"
            points = analysis.points
        if (
            details.get("pose_session", "").endswith("-empty")
            and details.get("reference_timestamp_ns", "") == ""
            and any(p.label == "person" for p in points)
        ):
            details["pose_target_json"] = ""
            details["pose_input_json"] = ""
        self.observations.writerow(
            {
                **details,
                "frame_index": number,
                "timestamp_ns": timestamp,
                "session_label": self.label,
                "wall_fraction": fraction,
                "segmentation_age_ms": analysis.segmentation_age_ms,
                "points_json": json.dumps(
                    [asdict(p) for p in points],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "skeletons_json": json.dumps(
                    [
                        [
                            {
                                "index": p.index,
                                "x": round(p.x, 6),
                                "y": round(p.y, 6),
                                "visibility": round(p.visibility, 4),
                                "z": round(p.z, 6) if p.z is not None else None,
                            }
                            for p in s.keypoints
                        ]
                        for s in analysis.skeletons
                    ],
                    separators=(",", ":"),
                ),
            }
        )
        if number % 16 == 0:
            self.file.flush()

    def _finish(self):
        try:
            if self.video is not None:
                self.video.release()
        finally:
            self.file.close()

    def __exit__(self, *exc):
        # Release the codec on the same thread that opened it, after the last frame.
        with self.worker:
            final = self.worker.submit(self._finish)
            try:
                for job in self.pending:
                    job.result()
            finally:
                final.result()
