from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ann import MLP
from .config import ANNConfig

# Largest float below 1.0, so genes stay in [0, 1).
_GENE_UPPER = float(np.nextafter(1.0, 0.0))


class SolutionCodec:
    """Map a flat particle to MLP parameters and optional activation genes."""

    def __init__(
        self,
        ann_config: ANNConfig,
        *,
        x_min: float = -5.0,
        x_max: float = 5.0,
        init_kind: str = "uniform",
        init_bound: float = 1.0,
    ) -> None:
        ann_config.validate()
        self.ann_config = ann_config
        self.mlp = self.make_mlp()
        self.n_params = self.mlp.n_params
        self.n_genes = self.mlp.n_hidden if ann_config.activation_encoding else 0
        self.dimensions = self.n_params + self.n_genes

        # Search bounds: weights/biases in [x_min, x_max], genes in [0, 1).
        self.lower = np.concatenate(
            (np.full(self.n_params, x_min), np.zeros(self.n_genes))
        )
        self.upper = np.concatenate(
            (np.full(self.n_params, x_max), np.full(self.n_genes, _GENE_UPPER))
        )

        # Initial position bounds.
        if init_kind == "uniform":
            self.init_lower = np.concatenate(
                (np.full(self.n_params, -abs(init_bound)), np.zeros(self.n_genes))
            )
            self.init_upper = np.concatenate(
                (np.full(self.n_params, abs(init_bound)), np.full(self.n_genes, _GENE_UPPER))
            )
        elif init_kind == "xavier":
            bounds = self.mlp.xavier_upper_bounds()
            self.init_lower = np.concatenate((-bounds, np.zeros(self.n_genes)))
            self.init_upper = np.concatenate((bounds, np.full(self.n_genes, _GENE_UPPER)))
        else:
            raise ValueError(f"unknown init_kind: {init_kind}")

    def make_mlp(self) -> MLP:
        cfg = self.ann_config
        return MLP(
            layer_sizes=cfg.layer_sizes,
            hidden_activations=cfg.hidden_activations,
            output_activation=cfg.output_activation,
        )

    def decode(self, theta: np.ndarray) -> MLP:
        """Build an MLP from a particle."""
        theta = np.asarray(theta, dtype=np.float64).ravel()
        if theta.size != self.dimensions:
            raise ValueError(f"expected {self.dimensions} values, got {theta.size}")
        mlp = self.make_mlp()
        mlp.set_params(theta[: self.n_params])
        if self.n_genes:
            mlp.set_activation_genes(theta[self.n_params :])
        return mlp


class FitnessEvaluator:
    """Score a particle with accuracy and MSE."""

    def __init__(self, X: np.ndarray, y: np.ndarray, codec: SolutionCodec) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.int64)
        self.codec = codec
        self.mlp = codec.make_mlp()

    def __call__(self, theta: np.ndarray) -> tuple[float, float]:
        theta = np.asarray(theta, dtype=np.float64).ravel()
        self.mlp.set_params(theta[: self.codec.n_params])
        if self.codec.n_genes:
            self.mlp.set_activation_genes(theta[self.codec.n_params :])
        proba = self.mlp.predict_proba(self.X)
        pred = (proba >= 0.5).astype(np.int64)
        accuracy = float(np.mean(pred == self.y))
        mse = float(np.mean((self.y.astype(np.float64) - proba) ** 2))
        return accuracy, mse


@dataclass
class Metrics:
    """Hold classification metrics and confusion-matrix counts."""

    accuracy: float
    mse: float
    precision: float
    recall: float
    f1: float
    tp: int
    tn: int
    fp: int
    fn: int

    def as_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "mse": self.mse,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "tp": self.tp,
            "tn": self.tn,
            "fp": self.fp,
            "fn": self.fn,
        }


def classification_metrics(mlp: MLP, X: np.ndarray, y: np.ndarray) -> Metrics:
    """Compute accuracy, MSE, precision, recall, F1 and the confusion matrix."""
    proba = mlp.predict_proba(X)
    pred = (proba >= 0.5).astype(np.int64)
    y = np.asarray(y, dtype=np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    # precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R).
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return Metrics(
        accuracy=float(np.mean(pred == y)),
        mse=float(np.mean((y.astype(np.float64) - proba) ** 2)),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )
