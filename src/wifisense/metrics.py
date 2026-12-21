"""Bounded session counters, independent of the video encoder and GUI."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Alignment:
    count: int = 0
    total: float = 0
    maximum: float = 0

    def add(self, delta):
        if delta is not None:
            self.count += 1
            self.total += abs(delta)
            self.maximum = max(self.maximum, abs(delta))

    def summary(self, frames):
        return {
            "matched": self.count,
            "missing": frames - self.count,
            "coverage_percent": round(100 * self.count / frames, 2) if frames else None,
            "mean_absolute_ms": round(self.total / self.count, 3)
            if self.count
            else None,
            "max_absolute_ms": round(self.maximum, 3) if self.count else None,
        }


class SessionMetrics:
    """Only keep totals. Never persist a source URI, serial port or raw frame."""

    def __init__(self, reference_offset_ms=None, csi_source=None):
        self.frames = self.pose_frames = self.projected = 0
        self.first = self.last = None
        self.skipped = self.reconnections = 0
        self.reference_offset_ms = reference_offset_ms
        self.csi_source = csi_source
        self.reference = Alignment()
        self.signal = Alignment()
        self.latency = Alignment()

    def update(self, timestamp, analysis, details, timing, csi_delta_ms):
        if self.first is None:
            self.first = timestamp
        self.last = timestamp
        self.frames += 1
        self.pose_frames += bool(analysis.skeletons)
        self.projected += details["projection_visible"]
        self.skipped = timing.skipped_frames
        self.reconnections = timing.reconnections
        self.reference.add(timing.reference_delta_ms)
        self.signal.add(csi_delta_ms)
        self.latency.add(timing.latency_ms)

    def save(self, directory: Path, video, synchronized, tolerance_ms):
        duration = (self.last - self.first) / 1e9 if self.frames else 0
        info = {
            "version": 1,
            "frames": self.frames,
            "elapsed_s": round(duration, 6),
            "frames_per_second": round((self.frames - 1) / duration, 2)
            if duration
            else None,
            "video_saved": bool(video and self.frames),
            "camera_pose_frames": self.pose_frames,
            "projection_frames": self.projected,
            "skipped_frames": self.skipped,
            "reconnections": self.reconnections,
            "mean_latency_ms": round(self.latency.total / self.latency.count, 3)
            if self.latency.count
            else None,
            "sync_tolerance_ms": tolerance_ms,
            "reference": None,
            "csi": None,
        }
        if self.reference_offset_ms is not None:
            info["reference"] = {
                **self.reference.summary(self.frames),
                "offset_ms": self.reference_offset_ms,
            }
        if self.csi_source:
            info["csi"] = {
                **self.signal.summary(self.frames),
                "source": self.csi_source,
                "synchronized_rows": synchronized,
            }
        with (directory / "session.json").open("x", encoding="utf-8") as file:
            json.dump(info, file, indent=2, allow_nan=False)
            file.write("\n")
