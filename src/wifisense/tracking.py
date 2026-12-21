"""Session-local point association and adaptive smoothing for display only."""

from dataclasses import dataclass, replace
from math import dist, hypot, pi
from statistics import median

from .vision import PoseSkeleton


@dataclass(frozen=True)
class Track:
    number: int
    pose: PoseSkeleton
    posture: str
    visibility: float


def posture(pose, aspect):
    """Use 2D knee angles. Avoid calling a seated person 'crouching'."""
    points = {p.index: (p.x * aspect, p.y) for p in pose.keypoints}
    bends = []
    for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):
        if not all(j in points for j in (hip, knee, ankle)):
            continue
        x, y = points[knee]
        a, b = points[hip][0] - x, points[hip][1] - y
        c, d = points[ankle][0] - x, points[ankle][1] - y
        length = hypot(a, b) * hypot(c, d)
        if length > 0.001:
            bends.append((a * c + b * d) / length)
    if not bends:
        return ""
    if min(bends) > -0.55:
        return "flexao"
    if max(bends) < -0.88:
        return "estendida"
    return ""


def _distance(a, b):
    common = a.keys() & b.keys()
    torso = common.intersection((11, 12, 23, 24))
    indices = torso if len(torso) >= 2 else common
    if not indices:
        return float("inf")
    return median(hypot(a[k].x - b[k].x, a[k].y - b[k].y) for k in indices)


def _associate(previous, observations):
    # Minimize total joint distance with unique assignments. A bit per current
    # detection keeps the search small (MediaPipe returns at most three).
    costs = {0: (0.0, {})}
    limit = 0.20
    for number, state in previous.items():
        distances = [_distance(state.raw, obs) for obs in observations]
        for mask, (cost, matches) in list(costs.items()):
            for i, distance in enumerate(distances):
                bit = 1 << i
                if mask & bit or distance >= limit:
                    continue
                candidate = cost + distance - limit
                if candidate < costs.get(mask | bit, (float("inf"),))[0]:
                    costs[mask | bit] = (candidate, {**matches, i: number})
    return min(costs.values(), key=lambda pair: pair[0])[1]


def _alpha(hz, dt):
    k = 2 * pi * dt * hz
    return k / (1 + k)


@dataclass
class _State:
    timestamp: int
    raw: dict
    filtered: dict
    speeds: dict


def _smooth(timestamp, raw, last):
    filtered, speeds = raw.copy(), {}
    if last is not None:
        dt = (timestamp - last.timestamp) * 1e-9
        if 0 < dt <= 0.2:
            for i in raw.keys() & last.raw.keys():
                point, before, base = raw[i], last.raw[i], last.filtered[i]
                speed = dist((point.x, point.y), (before.x, before.y)) / dt
                previous = last.speeds.get(i, 0.0)
                speeds[i] = previous + _alpha(2.5, dt) * (speed - previous)
                gain = _alpha(1.6 + 14.0 * speeds[i], dt)
                z = point.z
                if z is not None and base.z is not None:
                    z = base.z + gain * (z - base.z)
                filtered[i] = replace(
                    point,
                    x=base.x + gain * (point.x - base.x),
                    y=base.y + gain * (point.y - base.y),
                    z=z,
                )
    return _State(timestamp, raw, filtered, speeds)


class PoseTracker:
    def __init__(self):
        self.previous = {}
        self.next_id = 1

    def update(self, timestamp, poses, aspect=1.0):
        self.previous = {
            n: p
            for n, p in self.previous.items()
            if 0 <= timestamp - p.timestamp <= 600_000_000
        }
        raw = [{p.index: p for p in pose.keypoints} for pose in poses if pose.keypoints]
        matches = _associate(self.previous, raw)
        active = []
        for i, points in enumerate(raw):
            number = matches.get(i)
            if number is None:
                number = self.next_id
                self.next_id += 1
            state = _smooth(timestamp, points, self.previous.get(number))
            self.previous[number] = state
            pose = PoseSkeleton(tuple(state.filtered.values()))
            visible = sum(p.visibility for p in points.values()) / len(points)
            active.append(Track(number, pose, posture(pose, aspect), visible))
        # Expired/recently lost tracks can match again, never draw a missing pose.
        return tuple(active)
