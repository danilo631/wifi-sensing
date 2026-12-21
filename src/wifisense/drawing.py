"""Shared rendering primitives. Coordinates are local to the supplied panel."""

from math import cos, radians, sin

import cv2
import numpy as np

from .vision import POSE_CONNECTIONS

GREEN = (139, 246, 91)
CYAN = (255, 224, 68)
ORANGE = (56, 146, 255)
WHITE = (241, 246, 238)
MUTED = (170, 185, 166)
INK = (21, 22, 14)
AA = cv2.LINE_AA
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Room:
    """Project an image-aligned pose plane. Only landmark z gives local depth."""

    def __init__(self, width, height, angle, *, aspect=None):
        self.w, self.h = width, height
        self.aspect = aspect or width / height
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


def label(image, text, position, color, scale, background=False):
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


def draw_tracks(image, tracks, source, color, room, scale, mask=None, *, compact=False):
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
        if len(tracks) == 1 or (not room and not compact):
            text += f"   vis {track.visibility:.0%}"
            if track.posture:
                text += "   " + track.posture
        label(
            layer,
            text,
            (left + 4, max(int(92 * scale), top - 7)),
            color,
            scale * 0.86,
            True,
        )
    if mask is not None:
        cv2.copyTo(layer, mask.astype(np.uint8), image)
