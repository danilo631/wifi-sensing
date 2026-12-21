"""Local camera overlays and an orbitable, relative pose view."""

import json
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .dashboard import Dashboard
from .drawing import (
    CYAN,
    FONT,
    GREEN,
    INK,
    MUTED,
    ORANGE,
    WHITE,
    Room,
    draw_tracks,
    label,
)
from .fusion import Projection, wall_outline
from .signal_buffer import Signal
from .tracking import PoseTracker, posture
from .vision import SceneAnalysis, draw_analysis

VIEWS = ("classic", "camera", "night", "room", "dashboard")


@dataclass(frozen=True)
class View:
    mode: str = "classic"
    angle: int = 25

    def __post_init__(self):
        if self.mode not in VIEWS or not -180 <= self.angle <= 180:
            raise ValueError("Vista inválida ou ângulo fora de -180 a 180 graus.")

    def key(self, key):
        if ord("1") <= key < ord("1") + len(VIEWS):
            return View(VIEWS[key - ord("1")], self.angle)
        if key in (ord("a"), ord("d")):
            return View(
                "dashboard" if self.mode == "dashboard" else "room",
                (self.angle + (15 if key == ord("d") else -15) + 180) % 360 - 180,
            )
        return self


def _signal_panel(image, signal: Signal | None, scale):
    h, w = image.shape[:2]
    width = min(w - 12, round(415 * scale))
    height = min(h // 3, round(166 * scale))
    if width < 90 or height < 38:
        return
    panel = image[h - height - 6 : h - 6, 6 : 6 + width]
    cv2.addWeighted(panel, 0.18, np.full_like(panel, INK), 0.82, 0, panel)
    if signal is None:
        label(panel, "CSI  /  sem amostra", (6, height // 2), MUTED, scale * 0.84)
        return
    features = signal.sample.features
    amps = [v for k, v in features.items() if k.startswith("amplitude_")]
    rssi = features.get("rssi")
    header = f"CSI  /  {len(amps)} subport."
    if rssi is not None:
        header += f"   {rssi:.0f} dBm"
    label(panel, header, (6, round(height * 0.21)), WHITE, scale * 0.82)
    if amps:
        # Max pooling keeps narrow peaks when there are more bins than pixels.
        n = min(len(amps), width - 12)
        indices = np.arange(n) * len(amps) // n
        values = np.maximum.reduceat(np.asarray(amps), indices)
        peak = max(1e-8, max(values))
        base = round(height * 0.68)
        for i, value in enumerate(values):
            x = 6 + i * (width - 12) // n
            y = base - round(height * 0.36 * max(0.0, value) / peak)
            right = max(x, 6 + (i + 1) * (width - 12) // n - 2)
            if value > 0:
                cv2.rectangle(panel, (x, y), (right, base), GREEN, -1)
    state = signal.motion.state
    if signal.rhythm and signal.rhythm.cycles_per_min is not None:
        state += f"   {signal.rhythm.cycles_per_min:.0f} ciclos/min"
    elif signal.motion.score is not None and signal.motion.threshold:
        state += f"   {signal.motion.score / signal.motion.threshold:.1f}x limiar"
    label(
        panel,
        state,
        (6, height - 6),
        ORANGE if signal.motion.state == "movimento" else GREEN,
        scale * 0.80,
    )


def _serialize_tracks(tracks, source):
    return [
        {
            "source": source,
            "id": t.number,
            "posture": t.posture,
            "visibility": round(t.visibility, 4),
        }
        for t in tracks
    ]


class Display:
    def __init__(self, pose_only=False, on_occlusion=False):
        self.primary = PoseTracker()
        self.secondary = PoseTracker()
        self.pose_only = pose_only
        self.on_occlusion = on_occlusion
        self.room = None
        self.room_key = None
        self.contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.start = None
        self.dashboard = Dashboard()

    def render(
        self,
        frame,
        timestamp,
        analysis: SceneAnalysis,
        projection: Projection,
        view: View,
        signal: Signal | None,
        has_signal: bool,
    ):
        h, w = frame.shape[:2]
        if signal is not None:
            self.dashboard.history.add(signal)
        if self.start is None:
            self.start = timestamp
        main = self.primary.update(timestamp, analysis.skeletons, w / h)
        observed = bool(main) or any(p.label == "person" for p in analysis.points)
        hidden = self.on_occlusion and observed
        other = self.secondary.update(
            timestamp, () if hidden else projection.poses, w / h
        )
        # Perspective changes apparent knee angles. Evaluate the unwarped pose.
        if other and projection.originals:
            other = tuple(
                replace(t, posture=posture(p, projection.aspect))
                for t, p in zip(other, projection.originals)
            )
        source = projection.source
        tracks = _serialize_tracks(main, "camera1") + _serialize_tracks(other, source)
        projection.details.update(
            view=view.mode,
            view_angle=view.angle if view.mode in ("room", "dashboard") else "",
            projection_visible=int(bool(other)),
            tracks_json=json.dumps(tracks, separators=(",", ":")),
        )
        if view.mode == "classic":
            image = draw_analysis(frame, analysis, pose_only=self.pose_only)
            if not hidden:
                projection.draw(image)
            return image

        color = CYAN if source == "camera2" else ORANGE
        name = "CAM 2" if source == "camera2" else "CSI EXP"
        count = (
            "SEM POSE"
            if not main
            else "1 POSE"
            if len(main) == 1
            else f"{len(main)} POSES"
        )
        status = f"CAM 1   {count}"
        if source and not hidden:
            if projection.box is None:
                status += "   /   SEM PAREDE"
            elif source == "camera2" and projection.reference_time is None:
                status += "   /   CAM 2 SEM PAR"
            elif source == "wifi" and projection.score is None:
                status += "   /   CSI SEM ESTIMATIVA"
            else:
                status += f"   /   PROJ {name} x{len(other)}"
                if projection.score is not None:
                    status += f"   {projection.score:.0%}"
        elapsed = (timestamp - self.start) // 1_000_000_000
        timer = f"{elapsed // 60:02d}:{elapsed % 60:02d}"
        if view.mode == "dashboard":
            return self.dashboard.render(
                frame,
                timestamp,
                main,
                other,
                name,
                color,
                projection,
                hidden,
                status,
                timer,
                view.angle,
                signal,
                has_signal,
            )

        room = None
        if view.mode == "room":
            if self.room_key != (w, h, view.angle):
                self.room_key = (w, h, view.angle)
                self.room = Room(w, h, view.angle)
            room = self.room
            image = room.base.copy()
        elif view.mode == "night":
            gray = self.contrast.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            low = cv2.convertScaleAbs(gray, alpha=0.30)
            image = cv2.merge((low, gray, low))
        else:
            image = frame.copy()

        scale = min(1.0, max(0.30, min(h / 870, w / 1450)))
        if not hidden and projection.box and not room:
            cv2.polylines(
                image,
                [wall_outline(frame, projection.box)],
                True,
                color,
                1,
                cv2.LINE_AA,
            )
        if has_signal:
            _signal_panel(image, signal, scale)
        draw_tracks(
            image, other, name, color, room, scale, None if room else projection.mask
        )
        draw_tracks(image, main, "CAM 1", GREEN, room, scale)
        bar = max(18, round(57 * scale))
        cv2.rectangle(image, (0, 0), (w, bar), INK, -1)
        title = {
            "room": f"SALA 3D   {view.angle} deg",
            "night": "NOTURNA",
            "camera": "CAMERA",
        }[view.mode]
        header = f"{title}     |     {status}     |     {timer}"
        label(image, header, (10, round(bar * 0.69)), WHITE, scale)
        if room:
            text = (
                "Z relativo da pose  /  projecao plana"
                if w > 950 * scale or not has_signal
                else "Z relativo"
            )
            width = cv2.getTextSize(text, FONT, scale * 0.82, 1)[0][0]
            label(image, text, (w - width - 10, h - 11), MUTED, scale * 0.82, True)
        return image
