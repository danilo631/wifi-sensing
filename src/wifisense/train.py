import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


FEATURE_BINS = 64
WALL_THRESHOLD = 0.1
MIN_SAMPLES_PER_CLASS = 10
MIN_VALIDATION_SAMPLES = 20


class CsiSceneNet(nn.Module):
    def __init__(self, input_size: int, object_classes: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.object_head = nn.Linear(32, object_classes)
        self.wall_head = nn.Linear(32, 2)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(features)
        return self.object_head(encoded), self.wall_head(encoded)


@dataclass(frozen=True)
class TrainingReport:
    model_path: Path
    train_samples: int
    validation_samples: int
    object_accuracy: float
    object_balanced_accuracy: float
    wall_accuracy: float
    wall_balanced_accuracy: float
    object_classes: tuple[str, ...]


@dataclass(frozen=True)
class CsiPrediction:
    object_label: str
    object_confidence: float
    wall_visible: bool
    wall_confidence: float


class CsiModelPredictor:
    def __init__(
        self,
        model: CsiSceneNet,
        classes: tuple[str, ...],
        mean: np.ndarray,
        scale: np.ndarray,
        device: torch.device,
    ) -> None:
        self.model = model.to(device).eval()
        self.classes = classes
        self.mean = mean
        self.scale = scale
        self.device = device

    @classmethod
    def from_file(cls, path: str | Path) -> "CsiModelPredictor":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        format_version = checkpoint.get("format_version")
        if format_version not in (1, 2):
            raise ValueError(f"Formato de modelo CSI não suportado: {path}.")
        classes = tuple(checkpoint["classes"])
        if len(classes) < 2:
            raise ValueError("O modelo CSI precisa conter pelo menos duas classes.")
        mean = np.asarray(checkpoint["mean"], dtype=np.float32)
        scale = np.asarray(checkpoint["scale"], dtype=np.float32)
        expected_size = {
            1: FEATURE_BINS + 1,
            2: FEATURE_BINS + 3,
        }[format_version]
        if mean.shape != (expected_size,) or scale.shape != (expected_size,):
            raise ValueError("Dimensões de normalização incompatíveis no modelo CSI.")
        model = CsiSceneNet(expected_size, len(classes))
        model.load_state_dict(checkpoint["state_dict"])
        return cls(model, classes, mean, scale, device)

    def predict(self, features: dict[str, float]) -> CsiPrediction:
        vector = _frame_features(
            json.dumps(features),
            include_radio_metadata=self.mean.size == FEATURE_BINS + 3,
        )
        normalized = (vector - self.mean) / self.scale
        tensor = torch.tensor(normalized, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            object_logits, wall_logits = self.model(tensor.unsqueeze(0))
            object_probabilities = torch.softmax(object_logits[0], dim=0)
            wall_probabilities = torch.softmax(wall_logits[0], dim=0)
        object_index = int(object_probabilities.argmax().item())
        wall_index = int(wall_probabilities.argmax().item())
        return CsiPrediction(
            object_label=self.classes[object_index],
            object_confidence=float(object_probabilities[object_index].item()),
            wall_visible=bool(wall_index),
            wall_confidence=float(wall_probabilities[wall_index].item()),
        )


def _numbered_features(features: dict[str, object]) -> list[float]:
    amplitude_keys = [
        key for key in features if key.startswith("amplitude_")
    ]
    prefix = "amplitude" if amplitude_keys else "csi"
    numbered = []
    for key, value in features.items():
        if not key.startswith(prefix + "_"):
            continue
        try:
            index = int(key[len(prefix) + 1 :])
            numbered.append((index, float(value)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Feature CSI inválida: {key}={value!r}.") from error
    numbered.sort(key=lambda item: item[0])
    return [value for _, value in numbered]


def _frame_features(
    serialized: str,
    include_radio_metadata: bool = True,
) -> np.ndarray:
    features = json.loads(serialized)
    if not isinstance(features, dict):
        raise ValueError("csi_features_json deve ser um objeto JSON.")
    values = _numbered_features(features)
    if not values:
        raise ValueError("A amostra não contém features de subportadoras CSI.")

    source_positions = np.linspace(0.0, 1.0, num=len(values))
    target_positions = np.linspace(0.0, 1.0, num=FEATURE_BINS)
    amplitudes = np.interp(target_positions, source_positions, values)
    radio_features = [float(features.get("rssi", 0.0)) / 100.0]
    if include_radio_metadata:
        radio_features.extend(
            (
                float(features.get("channel", 0.0)) / 14.0,
                float(features.get("noise_floor", 0.0)) / 100.0,
            )
        )
    return np.concatenate(
        (amplitudes, np.asarray(radio_features, dtype=np.float32))
    ).astype(np.float32)


def _object_label(serialized: str) -> str:
    points = json.loads(serialized or "[]")
    if not isinstance(points, list):
        raise ValueError("points_json deve ser uma lista.")
    labels = [
        point["label"]
        for point in points
        if isinstance(point, dict) and isinstance(point.get("label"), str)
    ]
    return Counter(labels).most_common(1)[0][0] if labels else "none"


def _load_samples(runs_root: Path):
    features = []
    object_labels = []
    wall_labels = []
    session_ids = []
    skipped = 0

    for path in sorted(runs_root.glob("*/synchronized.csv")):
        with path.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            required = {
                "timestamp_ns",
                "wall_fraction",
                "points_json",
                "csi_features_json",
            }
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"Colunas ausentes em {path}.")
            for row in reader:
                try:
                    if not row.get("csi_features_json"):
                        skipped += 1
                        continue
                    vector = _frame_features(row["csi_features_json"])
                    wall_fraction = float(row["wall_fraction"])
                    if not 0 <= wall_fraction <= 1:
                        raise ValueError("wall_fraction deve estar entre zero e um.")
                    object_label = _object_label(row["points_json"])
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    skipped += 1
                    continue
                features.append(vector)
                object_labels.append(object_label)
                wall_labels.append(int(wall_fraction >= WALL_THRESHOLD))
                session_ids.append(path.parent.name)

    if skipped:
        print(f"Aviso: {skipped} linhas sem dados válidos foram ignoradas.")
    if not features:
        raise ValueError(
            f"Nenhuma observação CSI válida encontrada em {runs_root}. "
            "Faça capturas com o ESP32 e a câmera primeiro."
        )
    return (
        np.stack(features),
        np.asarray(object_labels),
        np.asarray(wall_labels, dtype=np.int64),
        np.asarray(session_ids),
    )


def _session_split(object_labels, wall_labels, session_ids):
    all_objects = set(object_labels.tolist())
    if len(all_objects) < 2:
        raise ValueError(
            "O treino precisa de pelo menos duas classes visuais de objeto; "
            "grave sessões com objetos diferentes."
        )
    if set(wall_labels.tolist()) != {0, 1}:
        raise ValueError(
            "O treino de parede precisa de exemplos com e sem parede visível "
            f"(limiar atual: {WALL_THRESHOLD:.0%})."
        )

    sessions = sorted(set(session_ids.tolist()))
    if len(sessions) < 2:
        raise ValueError(
            "Grave pelo menos duas sessões para validar em uma sessão separada."
        )

    candidates = []
    for validation_session in sessions:
        validation = session_ids == validation_session
        training = ~validation
        if int(validation.sum()) < MIN_VALIDATION_SAMPLES:
            continue
        if set(object_labels[training].tolist()) != all_objects:
            continue
        if set(wall_labels[training].tolist()) != {0, 1}:
            continue
        if len(set(object_labels[validation].tolist())) < 2:
            continue
        if set(wall_labels[validation].tolist()) != {0, 1}:
            continue
        candidates.append((int(validation.sum()), training, validation))

    if not candidates:
        raise ValueError(
            "As sessões não contêm classes suficientes para separar treino e "
            "validação. Grave cada classe em mais de uma sessão."
        )
    _, training, validation = max(candidates, key=lambda item: item[0])
    return training, validation


def _balanced_accuracy(expected: np.ndarray, predicted: np.ndarray) -> float:
    labels = np.unique(expected)
    if not len(labels):
        raise ValueError("Não há rótulos para calcular balanced accuracy.")
    return float(
        np.mean(
            [
                (predicted[expected == label] == label).mean()
                for label in labels
            ]
        )
    )


def train_csi_model(
    runs_root: str | Path = "runs",
    model_path: str | Path = "runs/models/csi_scene_model.pt",
    epochs: int = 40,
) -> TrainingReport:
    if epochs < 1:
        raise ValueError("epochs deve ser maior que zero.")
    runs_root = Path(runs_root)
    vectors, raw_objects, wall_labels, session_ids = _load_samples(runs_root)
    classes = tuple(sorted(set(raw_objects.tolist())))
    object_to_index = {label: index for index, label in enumerate(classes)}
    object_labels = np.asarray(
        [object_to_index[label] for label in raw_objects],
        dtype=np.int64,
    )
    training_mask, validation_mask = _session_split(
        raw_objects,
        wall_labels,
        session_ids,
    )

    train_counts = Counter(raw_objects[training_mask].tolist())
    underrepresented = [
        label for label in classes if train_counts[label] < MIN_SAMPLES_PER_CLASS
    ]
    if underrepresented:
        raise ValueError(
            "São necessárias pelo menos "
            f"{MIN_SAMPLES_PER_CLASS} amostras de treino por classe; "
            f"faltam: {', '.join(underrepresented)}."
        )

    mean = vectors[training_mask].mean(axis=0)
    scale = vectors[training_mask].std(axis=0)
    scale[scale < 1e-6] = 1.0
    normalized = (vectors - mean) / scale

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    loader_generator = torch.Generator().manual_seed(42)
    model = CsiSceneNet(FEATURE_BINS + 3, len(classes)).to(device)
    train_tensors = TensorDataset(
        torch.tensor(normalized[training_mask], dtype=torch.float32),
        torch.tensor(object_labels[training_mask], dtype=torch.long),
        torch.tensor(wall_labels[training_mask], dtype=torch.long),
    )
    loader = DataLoader(
        train_tensors,
        batch_size=64,
        shuffle=True,
        generator=loader_generator,
    )
    object_counts = torch.bincount(
        torch.tensor(object_labels[training_mask], dtype=torch.long),
        minlength=len(classes),
    ).float()
    object_weights = (object_counts.sum() / (len(classes) * object_counts)).to(device)
    wall_counts = torch.bincount(
        torch.tensor(wall_labels[training_mask], dtype=torch.long),
        minlength=2,
    ).float()
    wall_weights = (wall_counts.sum() / (2 * wall_counts)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for _ in range(epochs):
        model.train()
        for batch_features, batch_objects, batch_walls in loader:
            batch_features = batch_features.to(device)
            batch_objects = batch_objects.to(device)
            batch_walls = batch_walls.to(device)
            optimizer.zero_grad(set_to_none=True)
            object_logits, wall_logits = model(batch_features)
            loss = nn.functional.cross_entropy(
                object_logits,
                batch_objects,
                weight=object_weights,
            ) + nn.functional.cross_entropy(
                wall_logits,
                batch_walls,
                weight=wall_weights,
            )
            loss.backward()
            optimizer.step()

    model.eval()
    validation_features = torch.tensor(
        normalized[validation_mask],
        dtype=torch.float32,
        device=device,
    )
    with torch.inference_mode():
        object_logits, wall_logits = model(validation_features)
        object_predictions = object_logits.argmax(dim=1).cpu().numpy()
        wall_predictions = wall_logits.argmax(dim=1).cpu().numpy()
    object_accuracy = float(
        (object_predictions == object_labels[validation_mask]).mean()
    )
    wall_accuracy = float((wall_predictions == wall_labels[validation_mask]).mean())
    object_balanced_accuracy = _balanced_accuracy(
        object_labels[validation_mask],
        object_predictions,
    )
    wall_balanced_accuracy = _balanced_accuracy(
        wall_labels[validation_mask],
        wall_predictions,
    )

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 2,
            "classes": list(classes),
            "feature_bins": FEATURE_BINS,
            "wall_threshold": WALL_THRESHOLD,
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "state_dict": model.cpu().state_dict(),
            "validation_sessions": sorted(set(session_ids[validation_mask].tolist())),
            "object_accuracy": object_accuracy,
            "object_balanced_accuracy": object_balanced_accuracy,
            "wall_accuracy": wall_accuracy,
            "wall_balanced_accuracy": wall_balanced_accuracy,
        },
        model_path,
    )
    return TrainingReport(
        model_path=model_path,
        train_samples=int(training_mask.sum()),
        validation_samples=int(validation_mask.sum()),
        object_accuracy=object_accuracy,
        object_balanced_accuracy=object_balanced_accuracy,
        wall_accuracy=wall_accuracy,
        wall_balanced_accuracy=wall_balanced_accuracy,
        object_classes=classes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina a rede local com CSI rotulado.")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--model", default="runs/models/csi_scene_model.pt")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    report = train_csi_model(args.runs, args.model, args.epochs)
    print(
        f"Modelo salvo em {report.model_path.resolve()}; "
        f"treino={report.train_samples}, validação={report.validation_samples}, "
        f"objetos={report.object_accuracy:.1%} "
        f"(balanced={report.object_balanced_accuracy:.1%}), "
        f"parede={report.wall_accuracy:.1%} "
        f"(balanced={report.wall_balanced_accuracy:.1%})."
    )


if __name__ == "__main__":
    main()
