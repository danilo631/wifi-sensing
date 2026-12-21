"""Render a labeled synthetic UI walkthrough. No sensor, inference or training."""

import argparse
from math import cos, pi, sin
from pathlib import Path

import cv2
import numpy as np

from wifisense.display import Display, View
from wifisense.fusion import Projection, project, wall_box, wall_outline
from wifisense.signal_buffer import SignalBuffer
from wifisense.vision import PoseKeypoint, PoseSkeleton, SceneAnalysis

W, H, FPS = 1280, 720, 24
WALL = wall_box("0.58,0.14,0.94,0.22,0.94,0.88,0.58,0.97")


def skeleton(x, t, bend=0.0):
    """A stick figure with a fixed leg length, articulated knees and elbows."""
    phase = 2 * pi * t
    hip = 0.88 - 0.36 * cos(bend)
    points = [PoseKeypoint(0, x, hip - 0.34, 1, -0.03)]
    for side in (0, 1):
        sign = 2 * side - 1
        swing = sign * sin(phase)

        def joint(index, dx, y, z=0.0, side=side, sign=sign):
            points.append(
                PoseKeypoint(index + side, x + sign * dx * H / W, y, 1.0, z * H / W)
            )

        joint(2 if not side else 4, 0.022, hip - 0.368, -0.048)
        joint(7, 0.043, hip - 0.335)
        joint(11, 0.105, hip - 0.24)
        angle = 0.57 + 0.4 * swing
        elbow = 0.105 + 0.14 * sin(angle)
        y = hip - 0.24 + 0.14 * cos(angle)
        joint(13, elbow, y, -0.026 * swing)
        joint(15, elbow + 0.10 * cos(2 * angle), y + 0.10 * sin(2 * angle), -0.11)
        joint(23, 0.068, hip)
        joint(25, 0.068 + 0.18 * sin(bend), hip + 0.18 * cos(bend), -0.025)
        joint(27, 0.068, 0.88)
        joint(29, 0.068, 0.9)
        joint(31, 0.116, 0.9, -0.045)
    return PoseSkeleton(tuple(points))


def studio():
    backdrop = np.empty((H, W, 3), np.uint8)
    backdrop[:] = np.linspace((22, 29, 38), (87, 94, 108), H)[:, None]
    cv2.rectangle(backdrop, (0, 490), (W, H), (35, 41, 47), -1)
    for x in range(-W, 2 * W, 160):
        cv2.line(backdrop, (round(x * 0.32) + 380, 490), (x, H), (68, 77, 87), 1)
    for y in (495, 520, 558, 610, 678):
        cv2.line(backdrop, (0, y), (W, y), (68, 77, 87), 1)
    for x in range(52, 740, 112):
        cv2.rectangle(backdrop, (x, 104), (x + 92, 373), (37, 43, 50), -1)
        cv2.rectangle(backdrop, (x + 5, 109), (x + 87, 368), (62, 72, 80), -1)
    cv2.fillConvexPoly(backdrop, wall_outline(backdrop, WALL), (95, 110, 120))
    cv2.line(backdrop, (740, 102), (740, 695), (202, 214, 220), 4)
    return backdrop


def frames():
    background = studio()
    mask = np.zeros((H, W), np.uint8)
    signal = SignalBuffer()
    display = Display(on_occlusion=True)
    for i in range(19 * FPS):
        t = i / FPS
        clock = round(t * 1e9)
        scene = background.copy()
        primary = ()
        secondary = ()
        view = View("night")
        if t < 4:
            primary = (skeleton(0.30 + 0.22 * (1 - cos(pi * t / 4)) / 2, t / 2),)
        elif t < 8:
            secondary = (
                skeleton(
                    0.44 + 0.16 * sin(pi * (t - 4) / 4),
                    t / 2,
                    1.03 * sin(pi * (t - 4) / 4) ** 2,
                ),
            )
        else:
            view = View(
                "room" if t < 14 else "dashboard", round(42 * sin((t - 8) * pi / 3))
            )
            primary = tuple(
                skeleton(0.24 + 0.26 * j, t / 2 + j / 3, 0.3 * (1 + sin(t * 2 + j)))
                for j in range(3)
            )
        analysis = SceneAnalysis(mask, 0.0, [], primary)
        proj = Projection(
            "camera2",
            project(secondary, WALL, False),
            WALL,
            None,
            clock,
            None,
            {},
            secondary,
            W / H,
        )
        for j in range(3):
            k = i * 3 + j
            phase = k / 11 if k > 120 else 0
            profile = {
                f"amplitude_{n}": 18
                + 8 * sin(n / 4 + phase)
                + 4 * cos(n / 2 + 2 * phase)
                for n in range(64)
            }
            signal._remember_sample(clock - (2 - j) * 13_888_889, profile)
        image = display.render(
            scene, clock, analysis, proj, view, signal.current(clock, 0), True
        )
        cv2.rectangle(image, (W - 256, 0), (W, 46), (39, 48, 60), -1)
        cv2.putText(
            image,
            "DEMO SINTETICA",
            (W - 236, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (113, 214, 255),
            2,
            cv2.LINE_AA,
        )
        yield image


def main():
    parser = argparse.ArgumentParser(
        description="Exemplo sintético das vistas, sem câmera ou ESP32"
    )
    parser.add_argument(
        "output", nargs="?", type=Path, default=Path("runs/painel-demo.mp4")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Escolha um arquivo que ainda não exista.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H)
    )
    if not writer.isOpened():
        parser.error("Não foi possível abrir o gravador mp4v.")
    try:
        for image in frames():
            writer.write(image)
    finally:
        writer.release()
    print(args.output)


if __name__ == "__main__":
    main()
