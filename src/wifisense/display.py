"""Local camera overlays and an orbitable, relative pose view."""

import json
from dataclasses import dataclass, replace
from math import cos, radians, sin

import cv2
import numpy as np

from .fusion import Projection, wall_outline
from .signal_buffer import Signal
from .tracking import PoseTracker, posture
from .vision import POSE_CONNECTIONS, SceneAnalysis, draw_analysis

VIEWS = ("classic", "camera", "night", "room")
GREEN = (139, 246, 91)
CYAN = (255, 224, 68)
ORANGE = (56, 146, 255)
WHITE = (241, 246, 238)
MUTED = (170, 185, 166)
INK = (21, 22, 14)
AA = cv2.LINE_AA
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class View:
    mode: str = "classic"
    angle: int = 25

    def __post_init__(self):
        if self.mode not in VIEWS or not -180 <= self.angle <= 180:
            raise ValueError("Vista inválida ou ângulo fora de -180 a 180 graus.")

    def key(self, key):
        if key in b"1234":
            return View(VIEWS[key - ord("1")], self.angle)
        if key in (ord("a"), ord("d")):
            return View(
                "room",
                (self.angle + (15 if key == ord("d") else -15) + 180) % 360 - 180,
            )
        return self


class Room:
    """Project an image-aligned pose plane. Only landmark z gives local depth."""

    def __init__(self, width, height, angle):
        self.w, self.h = width, height
        self.aspect = width / height
        self.s, self.c = sin(radians(angle)), cos(radians(angle))
        self.scale = min(height * 0.66, width * 0.74 / max(1, self.aspect))
        self.base = np.empty((height, width, 3), np.uint8)
        self.base[:] = np.linspace((17, 13, 9), (35, 29, 13), height)[:, None]
        for i in range(-12, 13):
            t = i / 8
            color = (72, 83, 37) if i == 0 else (49, 56, 27)
            cv2.line(
                self.base, self.point(t, 1, -1.5), self.point(t, 1, 1.5), color, 1, AA
            )
            cv2.line(
                self.base, self.point(-1.5, 1, t), self.point(1.5, 1, t), color, 1, AA
            )
        for x in (-0.5, 0.5):
            cv2.line(
                self.base, self.point(x, 0, 0), self.point(x, 1, 0), (66, 74, 42), 1, AA
            )
        cv2.line(
            self.base,
            self.point(-0.5, 0, 0),
            self.point(0.5, 0, 0),
            (66, 74, 42),
            1,
            AA,
        )

    def point(self, x, y, z):
        horizontal = self.c * x + self.s * z
        depth = self.c * z - self.s * x
        return (
            round(self.w * 0.5 + self.scale * self.aspect * horizontal),
            round(self.h * 0.50 + self.scale * (y - 0.5 - 0.26 * depth)),
        )

    def landmark(self, p):
        return self.point(p.x - 0.5, p.y, p.z or 0.0)


def _label(image, text, position, color, scale, background=False):
    h, w = image.shape[:2]
    width, height = cv2.getTextSize(text, FONT, scale, 1)[0]
    if width > w - 12:
        scale *= max(0.05, (w - 12) / width)
        width, height = cv2.getTextSize(text, FONT, scale, 1)[0]
    x, y = position
    x = max(4, min(x, w - width - 5))
    y = max(height + 3, min(y, h - 6))
    if background:
        cv2.rectangle(image, (x - 4, y - height - 4), (x + width + 4, y + 4), INK, -1)
    cv2.putText(image, text, (x, y), FONT, scale, color, 1, AA)


def _brackets(image, x, y, right, bottom, color, size):
    for a, dx in ((x, size), (right, -size)):
        for b, dy in ((y, size), (bottom, -size)):
            cv2.line(image, (a + dx, b), (a, b), color, 1, AA)
            cv2.line(image, (a, b), (a, b + dy), color, 1, AA)


def _draw_tracks(image, tracks, source, color, room, scale, mask=None):
    h, w = image.shape[:2]
    layer = image.copy() if mask is not None else image
    radius = max(2, round(scale * 6))
    for track in tracks:
        coords = {
            p.index: room.landmark(p)
            if room
            else (round(p.x * (w - 1)), round(p.y * (h - 1)))
            for p in track.pose.keypoints
        }
        xs, ys = zip(*coords.values())
        pad = radius * 3
        left, top = min(xs) - pad, min(ys) - pad
        if room is None:
            _brackets(layer, left, top, max(xs) + pad, max(ys) + pad, color, pad)
        if {0, 11, 12} <= coords.keys():
            neck = tuple((a + b) // 2 for a, b in zip(coords[11], coords[12]))
            cv2.line(layer, coords[0], neck, INK, radius + 1, AA)
            cv2.line(layer, coords[0], neck, color, max(1, radius - 1), AA)
        for a, b in POSE_CONNECTIONS:
            if a in coords and b in coords:
                cv2.line(layer, coords[a], coords[b], INK, radius + 1, AA)
                cv2.line(layer, coords[a], coords[b], color, max(1, radius - 1), AA)
        for xy in coords.values():
            cv2.circle(layer, xy, radius + 1, INK, -1, AA)
            cv2.circle(layer, xy, radius, color, -1, AA)
            cv2.circle(layer, xy, max(1, radius // 2), WHITE, -1, AA)
        text = f"{source} #{track.number}"
        if not room or len(tracks) == 1:
            text += f"   vis {track.visibility:.0%}"
        if track.posture and (not room or len(tracks) == 1):
            text += "   " + track.posture
        _label(
            layer,
            text,
            (left + 4, max(int(92 * scale), top - 7)),
            color,
            scale * 0.86,
            True,
        )
    if mask is not None:
        cv2.copyTo(layer, mask.astype(np.uint8), image)


def _signal_panel(image, signal: Signal | None, scale):
    h, w = image.shape[:2]
    width = min(w - 12, round(415 * scale))
    height = min(h // 3, round(166 * scale))
    if width < 90 or height < 38:
        return
    panel = image[h - height - 6 : h - 6, 6 : 6 + width]
    cv2.addWeighted(panel, 0.18, np.full_like(panel, INK), 0.82, 0, panel)
    if signal is None:
        _label(panel, "CSI  /  sem amostra", (6, height // 2), MUTED, scale * 0.84)
        return
    features = signal.sample.features
    amps = [v for k, v in features.items() if k.startswith("amplitude_")]
    rssi = features.get("rssi")
    header = f"CSI  /  {len(amps)} subport."
    if rssi is not None:
        header += f"   {rssi:.0f} dBm"
    _label(panel, header, (6, round(height * 0.21)), WHITE, scale * 0.82)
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
    _label(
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
            view_angle=view.angle if view.mode == "room" else "",
            projection_visible=int(bool(other)),
            tracks_json=json.dumps(tracks, separators=(",", ":")),
        )
        if view.mode == "classic":
            image = draw_analysis(frame, analysis, pose_only=self.pose_only)
            if not hidden:
                projection.draw(image)
            return image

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
        color = CYAN if source == "camera2" else ORANGE
        name = "CAM 2" if source == "camera2" else "CSI EXP"
        if not hidden and projection.box and not room:
            cv2.polylines(
                image, [wall_outline(frame, projection.box)], True, color, 1, AA
            )
        if has_signal:
            _signal_panel(image, signal, scale)
        _draw_tracks(
            image, other, name, color, room, scale, None if room else projection.mask
        )
        _draw_tracks(image, main, "CAM 1", GREEN, room, scale)
        bar = max(18, round(57 * scale))
        cv2.rectangle(image, (0, 0), (w, bar), INK, -1)
        title = {
            "room": f"SALA 3D   {view.angle} deg",
            "night": "NOTURNA",
            "camera": "CAMERA",
        }[view.mode]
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
        header = f"{title}     |     {status}     |     {timer}"
        _label(image, header, (10, round(bar * 0.69)), WHITE, scale)
        if room:
            text = (
                "Z relativo da pose  /  projecao plana"
                if w > 950 * scale or not has_signal
                else "Z relativo"
            )
            width = cv2.getTextSize(text, FONT, scale * 0.82, 1)[0][0]
            _label(image, text, (w - width - 10, h - 11), MUTED, scale * 0.82, True)
        return image
