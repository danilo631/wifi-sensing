"""Single-person CSI pose regression supervised by a fixed reference camera."""

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .vision import PoseKeypoint, PoseSkeleton

# MediaPipe indices in COCO order. Preserve original indices in exported poses.
JOINTS = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
TORSO = (5, 6, 11, 12)
WINDOW = 8
BINS = 32
WIDTH = BINS + 2
ROLES = ("train-person", "train-empty", "validation-person", "validation-empty")
DEFAULT_MODEL = "runs/models/csi_pose.pt"


def encode_window(samples):
    """Use the same causal feature extractor for capture and prediction."""
    if len(samples) != WINDOW:
        return None
    previous = None
    vectors = []
    for t, features in samples:
        channel = features.get("channel")
        if previous is not None:
            last_t, last_channel = previous
            if channel != last_channel or not 0 < t - last_t <= 200_000_000:
                return None
        previous = t, channel
        n = sum(k.startswith("amplitude_") for k in features)
        if n < 2 or any(f"amplitude_{i}" not in features for i in range(n)):
            return None
        values = [features[f"amplitude_{i}"] for i in range(n)]
        amp = np.interp(np.linspace(0, n - 1, BINS), np.arange(n), values)
        norm = np.linalg.norm(amp)
        if norm <= 0 or not np.isfinite(norm):
            return None
        vectors.append([*(amp / norm), np.log1p(norm), features.get("rssi", 0) / 100])
    return np.asarray(vectors, dtype=np.float32)


def target_for(role, skeletons):
    if role.endswith("-empty"):
        return None if skeletons else []
    if not role.endswith("-person") or len(skeletons) != 1:
        return None
    points = {
        p.index: [p.x, p.y, 1] for p in skeletons[0].keypoints if p.visibility >= 0.5
    }
    target = [points.get(i, [0, 0, 0]) for i in JOINTS]
    if not all(target[i][2] for i in TORSO) or sum(p[2] for p in target) < 8:
        return None
    return target


class PoseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(WIDTH, 48),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(WINDOW * 48, 96),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.presence = nn.Linear(96, 1)
        self.joints = nn.Linear(96, len(JOINTS) * 3)

    def forward(self, x):
        encoded = self.encoder(x)
        return self.presence(encoded).squeeze(-1), self.joints(encoded).view(
            -1, len(JOINTS), 3
        )


def _dataset(root):
    groups = {role: [] for role in ROLES}
    sessions = set()
    seen = set()
    for path in sorted(Path(root).glob("*/observations.csv")):
        role = None
        last = None
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if not row.get("pose_session"):
                    continue
                role = role or row["pose_session"]
                if role not in groups or role != row["pose_session"]:
                    raise ValueError(f"Sessão de pose inconsistente em {path}.")
                if not row.get("pose_input_json") or not row.get("pose_target_json"):
                    continue
                t = int(row["pose_csi_ns"])
                if last is not None and t <= last:
                    continue
                last = t
                x = np.asarray(json.loads(row["pose_input_json"]), dtype=np.float32)
                target = json.loads(row["pose_target_json"])
                if bool(target) != role.endswith("-person"):
                    raise ValueError(f"Rótulo de pose incompatível em {path}.")
                y = np.asarray(
                    target if target else np.zeros((17, 3)), dtype=np.float32
                )
                if (
                    x.shape != (WINDOW, WIDTH)
                    or not np.isfinite(x).all()
                    or y.shape != (17, 3)
                    or not ((0 <= y) & (y <= 1)).all()
                ):
                    raise ValueError(f"Dados inválidos em {path}.")
                if target and (not y[list(TORSO), 2].all() or y[:, 2].sum() < 8):
                    raise ValueError(f"Pose incompleta em {path}.")
                key = (t, hashlib.sha256(x.tobytes()).digest())
                if key in seen:
                    raise ValueError(
                        "Janela CSI duplicada entre sessões. Remova cópias da mesma captura."
                    )
                seen.add(key)
                groups[role].append((x, y))
                sessions.add(path.parent.name)
    for role, samples in groups.items():
        if len(samples) < 30:
            raise ValueError(
                f"{role}: {len(samples)}/30 exemplos válidos. Grave mais sessões."
            )

    def split(prefix):
        rows = groups[prefix + "-person"] + groups[prefix + "-empty"]
        return tuple(torch.from_numpy(np.stack(values)) for values in zip(*rows))

    return split("train"), split("validation"), sorted(sessions)


def _in_range(x):
    return torch.isfinite(x).all(dim=(1, 2)) & (x.square().mean(dim=(1, 2)) <= 16)


def _decode(logits, joints):
    prob = logits.sigmoid()
    points = joints.sigmoid()
    visible = points[:, :, 2] >= 0.5
    active = (prob >= 0.8) & visible[:, TORSO].all(dim=1) & (visible.sum(dim=1) >= 8)
    return prob, points, visible & active[:, None], active


def _metrics(model, x, y, train_y):
    _, points, shown, active = _decode(*model(x))
    active &= _in_range(x)
    shown &= active[:, None]
    mask = y[:, :, 2].bool()
    positive = mask.any(dim=1)
    xy = y[:, :, :2]
    torso = xy[:, 5:7].mean(1) - xy[:, 11:13].mean(1)
    radius = 0.2 * torso.norm(dim=1, keepdim=True)
    correct = (points[:, :, :2] - xy).norm(dim=2) <= radius
    mean_pose = train_y[:, :, :2].sum(0) / train_y[:, :, 2].sum(0).clamp_min(1)[:, None]
    baseline = (mean_pose - xy).norm(dim=2) <= radius
    return {
        "sensitivity": active[positive].float().mean().item(),
        "specificity": (~active[~positive]).float().mean().item(),
        "pck": (correct & shown)[mask].float().mean().item(),
        "baseline": baseline[mask].float().mean().item(),
    }


def approved(metrics):
    return (
        metrics["sensitivity"] >= 0.65
        and metrics["specificity"] >= 0.85
        and metrics["pck"] >= 0.50
        and metrics["pck"] >= metrics["baseline"] + 0.05
    )


@dataclass(frozen=True)
class PoseReport:
    train: int
    validation: int
    metrics: dict
    path: Path

    def __str__(self):
        m = self.metrics
        status = "habilitada" if approved(m) else "bloqueada"
        return (
            f"Pose {status} | treino {self.train}, validação {self.validation} | "
            f"sensibilidade {m['sensitivity']:.1%}, especificidade {m['specificity']:.1%}, "
            f"PCK@20 {m['pck']:.1%} (média fixa {m['baseline']:.1%}) | {self.path}"
        )


def train_pose(root="runs", output=DEFAULT_MODEL, epochs=60):
    if epochs < 1:
        raise ValueError("Use ao menos uma época.")
    (x, y), (vx, vy), sessions = _dataset(root)
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(0.001)
    x = (x - mean) / scale
    vx = (vx - mean) / scale
    torch.manual_seed(42)
    net = PoseNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    present = y[:, :, 2].any(dim=1).float()
    weight = (1 - present).sum() / present.sum()
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(64):
            logits, joints = net(x[batch])
            target = y[batch]
            loss = F.binary_cross_entropy_with_logits(
                logits, present[batch], pos_weight=weight
            )
            pos = present[batch].bool()
            if pos.any():
                loss = loss + F.binary_cross_entropy_with_logits(
                    joints[pos, :, 2], target[pos, :, 2]
                )
                mask = target[:, :, 2].bool()
                loss = loss + 15 * F.smooth_l1_loss(
                    joints[:, :, :2].sigmoid()[mask], target[:, :, :2][mask], beta=0.05
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        metrics = _metrics(net, vx, vy, y)
    path = Path(output)
    if not approved(metrics) and path.exists():
        path = path.with_name(path.stem + ".blocked" + path.suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "csi-pose-v1",
            "state": net.state_dict(),
            "mean": mean,
            "scale": scale,
            "metrics": metrics,
            "sessions": sessions,
        },
        path,
    )
    return PoseReport(len(x), len(vx), metrics, path)


class PosePredictor:
    def __init__(self, path):
        if not Path(path).is_file():
            raise ValueError(
                "Modelo de pose ausente. Treine e valide a pose antes de projetar por CSI."
            )
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") != "csi-pose-v1" or not approved(data["metrics"]):
            raise ValueError("Modelo de pose incompatível ou bloqueado pela validação.")
        self.model = PoseNet()
        self.model.load_state_dict(data["state"])
        self.model.eval()
        self.mean, self.scale = data["mean"], data["scale"]

    @torch.inference_mode()
    def predict(self, vector):
        x = (torch.from_numpy(vector) - self.mean) / self.scale
        if not _in_range(x[None]).item():
            return None, ()
        prob, points, shown, active = _decode(*self.model(x[None]))
        if not active.item():
            return prob.item(), ()
        skeleton = PoseSkeleton(
            tuple(
                PoseKeypoint(index, *point.tolist())
                for index, point, keep in zip(JOINTS, points[0], shown[0])
                if keep
            )
        )
        return prob.item(), (skeleton,)


def main():
    parser = argparse.ArgumentParser(
        description="Treinar pose experimental de uma pessoa por CSI"
    )
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    try:
        print(train_pose(args.runs, args.output, args.epochs))
    except (OSError, ValueError) as error:
        parser.error(str(error))
