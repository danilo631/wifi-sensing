"""Composite camera, relative pose and a timestamped CSI waterfall."""

from collections import deque

import cv2
import numpy as np

from .drawing import (
    AA,
    CYAN,
    GREEN,
    INK,
    MUTED,
    ORANGE,
    WHITE,
    Room,
    draw_tracks,
    label,
)
from .fusion import wall_outline

# Ten seconds at eight columns per second, independent of display FPS.
STEP = 125_000_000
COLUMNS = 80
ROWS = 48
BACKGROUND = (24, 21, 15)
PANEL = (39, 34, 23)


class SignalHistory:
    """Keep the last observed CSI profile per time slot and leave holes blank."""

    def __init__(self):
        self.samples = deque(maxlen=COLUMNS)
        self.link = None
        self.last = None

    def add(self, signal):
        sample = signal.sample
        t = sample.timestamp_ns
        if self.last == t:
            return
        values = sample.features
        keys = tuple(k for k in values if k.startswith("amplitude_"))
        link = values.get("channel"), keys
        if link != self.link or (self.last is not None and t < self.last):
            self.samples.clear()
        self.link, self.last = link, t
        if len(keys) < 2:
            return
        amps = np.asarray([values[k] for k in keys])
        peak = float(amps.max())
        if not np.isfinite(peak) or peak <= 0:
            return
        # Normalize away common gain. Retain gradual changes in the profile.
        unit = amps / peak
        normalized = unit / np.sqrt(np.mean(unit**2))
        profile = np.interp(
            np.linspace(0, len(amps) - 1, ROWS), np.arange(len(amps)), normalized
        )
        slot = t // STEP
        if self.samples and self.samples[-1][0] == slot:
            self.samples.pop()
        self.samples.append((slot, (np.clip(profile, 0, 2) * 127).astype(np.uint8)))

    def pixels(self, timestamp):
        now = timestamp // STEP
        grid = np.zeros((ROWS, COLUMNS), np.uint8)
        missing = np.ones(COLUMNS, bool)
        for slot, profile in reversed(self.samples):
            column = COLUMNS - 1 - (now - slot)
            if column < 0:
                break
            if column < COLUMNS:
                grid[:, column] = profile
                missing[column] = False
        heat = cv2.applyColorMap(grid, cv2.COLORMAP_VIRIDIS)
        heat[:, missing] = INK
        return heat


class Dashboard:
    def __init__(self):
        self.history = SignalHistory()
        self.room = None
        self.room_key = None

    def render(
        self,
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
        angle,
        signal,
        has_signal,
    ):
        # Both panels share the same tracked poses and the same inference.
        h, w = frame.shape[:2]
        width, height = max(480, w), max(300, h)
        image = np.full((height, width, 3), BACKGROUND, np.uint8)
        gap = max(6, round(min(width, height) * 0.018))
        scale = min(width / 1450, height / 830, 1.2)
        left = round((width - 3 * gap) * 0.59)
        right = width - left - 3 * gap
        top = max(24, round(height * 0.085))
        panel_h = round(left * height / width)
        bottom = top + panel_h
        start = 2 * gap + left
        label(
            image,
            f"PAINEL    /    {status}",
            (gap, round(top * 0.66)),
            WHITE,
            scale * 0.90,
        )
        label(
            image,
            timer,
            (width - round(scale * 112), round(top * 0.66)),
            GREEN,
            scale * 0.90,
        )
        camera = cv2.resize(frame, (left, panel_h), interpolation=cv2.INTER_AREA)
        mask = None
        if not hidden and projection.box:
            cv2.polylines(
                camera, [wall_outline(camera, projection.box)], True, color, 1, AA
            )
            if projection.mask is not None:
                mask = cv2.resize(
                    projection.mask.astype(np.uint8),
                    (left, panel_h),
                    interpolation=cv2.INTER_NEAREST,
                )
        key = (right, panel_h, angle, w, h)
        if key != self.room_key:
            self.room = Room(right, panel_h, angle, aspect=w / h)
            self.room_key = key
        room = self.room.base.copy()
        for surface, model in ((camera, None), (room, self.room)):
            draw_tracks(
                surface,
                other,
                name,
                color,
                model,
                scale * 0.7,
                mask if model is None else None,
                compact=True,
            )
            draw_tracks(surface, main, "CAM 1", GREEN, model, scale * 0.7, compact=True)
        label(
            room,
            f"SALA 3D   /   Z relativo   {angle} deg",
            (gap, 2 * gap),
            MUTED,
            scale * 0.74,
        )
        image[top:bottom, gap : gap + left] = camera
        image[top:bottom, start : start + right] = room

        row = bottom + gap
        footer = image[row:-gap, gap:-gap]
        footer[:] = PANEL
        size = footer.shape[0]
        if has_signal:
            label(
                footer,
                "CSI    /    SUBPORTADORAS    /    10 s",
                (gap, round(size * 0.2)),
                CYAN,
                scale * 0.83,
            )
            pixels = self.history.pixels(timestamp)
            plot = footer[round(size * 0.3) : -gap, gap : left - gap]
            cv2.resize(
                pixels,
                (plot.shape[1], plot.shape[0]),
                dst=plot,
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            label(footer, "CSI DESATIVADO", (gap, round(size * 0.34)), MUTED, scale)
            label(
                footer,
                "Conecte o ESP32 ou use um CSV no replay.",
                (gap, round(size * 0.69)),
                WHITE,
                scale * 0.83,
            )
        details = footer[:, left + gap :]
        x = gap
        delta = (
            None
            if projection.reference_time is None
            else (projection.reference_time - timestamp) / 1e6
        )
        ref = (
            "CAM 2    sem par" if projection.source == "camera2" else "CAM 1    somente"
        )
        if delta is not None:
            ref = f"CAM 2    {delta:+.1f} ms"
        elif projection.source == "wifi":
            ref = "CSI    pose experimental"
        label(details, ref, (x, round(size * 0.22)), WHITE, scale * 0.90)
        if signal:
            motion = signal.motion.state
            rssi = signal.sample.features.get("rssi")
            reading = f"{rssi:.0f} dBm" if rssi is not None else "RSSI indisponivel"
            age = (timestamp - signal.sample.timestamp_ns) / 1e6
            if signal.rhythm and signal.rhythm.cycles_per_min is not None:
                motion += f"    {signal.rhythm.cycles_per_min:.0f} ciclos/min"
            label(
                details,
                motion,
                (x, round(size * 0.55)),
                ORANGE if signal.motion.state == "movimento" else GREEN,
                scale,
            )
            label(
                details,
                f"{reading}    /    CSI {age:.0f} ms",
                (x, round(size * 0.86)),
                MUTED,
                scale * 0.8,
            )
        else:
            label(
                details,
                "CSI sem amostra" if has_signal else "Somente imagem",
                (x, round(size * 0.66)),
                MUTED,
                scale * 0.88,
            )
        return (
            image
            if (height, width) == (h, w)
            else cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        )
