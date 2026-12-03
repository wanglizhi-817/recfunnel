from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from .io import number


DEFAULT_FEATURES = (
    "feature_relevance",
    "feature_popularity",
    "feature_freshness",
    "feature_price",
)


def sigmoid(value: float) -> float:
    value = max(-35.0, min(35.0, value))
    return 1.0 / (1.0 + math.exp(-value))


@dataclass
class DistilledLinearRanker:
    """Small dependency-free student used to make the repair protocol auditable."""

    features: tuple[str, ...] = DEFAULT_FEATURES
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0
    means: list[float] = field(default_factory=list)
    scales: list[float] = field(default_factory=list)

    def _vector(self, row: Mapping[str, object]) -> list[float]:
        raw = [number(row, name) for name in self.features]
        if not self.means:
            return raw
        return [(value - mean) / scale for value, mean, scale in zip(raw, self.means, self.scales)]

    def predict(self, row: Mapping[str, object]) -> float:
        vector = self._vector(row)
        return sigmoid(self.bias + sum(weight * value for weight, value in zip(self.weights, vector)))

    def fit(
        self,
        rows: Sequence[Mapping[str, object]],
        *,
        epochs: int = 30,
        learning_rate: float = 0.04,
        alpha: float = 0.75,
        temperature: float = 1.4,
        positive_weight: float = 2.0,
        l2: float = 1e-4,
        seed: int = 7,
    ) -> "DistilledLinearRanker":
        if not rows:
            raise ValueError("training rows cannot be empty")
        columns = [[number(row, feature) for row in rows] for feature in self.features]
        self.means = [sum(column) / len(column) for column in columns]
        self.scales = []
        for column, mean in zip(columns, self.means):
            variance = sum((value - mean) ** 2 for value in column) / max(1, len(column) - 1)
            self.scales.append(max(1e-6, math.sqrt(variance)))
        self.weights = [0.0] * len(self.features)
        self.bias = 0.0
        order = list(range(len(rows)))
        rng = random.Random(seed)
        for epoch in range(epochs):
            rng.shuffle(order)
            rate = learning_rate / (1.0 + 0.04 * epoch)
            for index in order:
                row = rows[index]
                vector = self._vector(row)
                teacher = sigmoid(number(row, "teacher_score") / max(1e-6, temperature))
                hard = 1.0 if number(row, "label") > 0 else 0.0
                target = alpha * teacher + (1.0 - alpha) * hard
                prediction = sigmoid(self.bias + sum(w * x for w, x in zip(self.weights, vector)))
                sample_weight = positive_weight if hard else 1.0
                error = sample_weight * (prediction - target)
                for offset, value in enumerate(vector):
                    self.weights[offset] -= rate * (error * value + l2 * self.weights[offset])
                self.bias -= rate * error
        return self

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({
            "schema_version": "1.0",
            "features": list(self.features),
            "weights": self.weights,
            "bias": self.bias,
            "means": self.means,
            "scales": self.scales,
        }, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "DistilledLinearRanker":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            features=tuple(data["features"]), weights=list(data["weights"]), bias=float(data["bias"]),
            means=list(data["means"]), scales=list(data["scales"]),
        )
