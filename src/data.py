from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import (
    DATA_PATH,
    INNER_SPLIT_SEED,
    SPLIT_SEED,
    TEST_FRACTION,
    VAL_FRACTION,
)


@dataclass
class Datasets:
    """Store the fit/validation/test arrays and scaler statistics."""

    X_fit: np.ndarray
    y_fit: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler_mean: np.ndarray | None = None
    scaler_std: np.ndarray | None = None

    def summary(self) -> dict:
        """Return sample and class counts for each split."""
        def counts(y: np.ndarray) -> dict[str, int]:
            values, counts_ = np.unique(y, return_counts=True)
            return {str(int(v)): int(c) for v, c in zip(values, counts_)}

        return {
            "n_fit": int(self.y_fit.size),
            "n_val": int(self.y_val.size),
            "n_test": int(self.y_test.size),
            "fit_classes": counts(self.y_fit),
            "val_classes": counts(self.y_val),
            "test_classes": counts(self.y_test),
            "standardised": self.scaler_mean is not None,
        }


def load_raw(path: str | Path = DATA_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Read 1372x5 and return four features plus the 0/1 label."""
    data = np.loadtxt(path, delimiter=",")
    if data.ndim != 2 or data.shape[1] != 5:
        raise ValueError(f"expected a 2-D file with 5 columns, got shape {data.shape}")
    X = data[:, :4].astype(np.float64)
    y = data[:, 4].astype(np.int64)
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("labels must be 0/1")
    return X, y


def _stratified_indices(
    y: np.ndarray, fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Split each class into held-out and kept indices."""
    held: list[int] = []
    kept: list[int] = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_held = int(round(idx.size * fraction))
        # Keep at least one row on each side.
        n_held = max(1, min(n_held, idx.size - 1))
        held.extend(idx[:n_held].tolist())
        kept.extend(idx[n_held:].tolist())
    return np.asarray(held, dtype=np.int64), np.asarray(kept, dtype=np.int64)


def load_datasets(
    path: str | Path = DATA_PATH,
    *,
    standardise: bool = True,
    split_seed: int = SPLIT_SEED,
    inner_seed: int = INNER_SPLIT_SEED,
    test_fraction: float = TEST_FRACTION,
    val_fraction: float = VAL_FRACTION,
) -> Datasets:
    """Build the outer/inner splits and standardise on the fit rows only."""
    X, y = load_raw(path)

    # Outer split: train/test.
    rng = np.random.default_rng(split_seed)
    test_rel, train_rel = _stratified_indices(y, test_fraction, rng)
    X_train, y_train = X[train_rel], y[train_rel]
    X_test, y_test = X[test_rel], y[test_rel]

    # Inner split: fit/validation.
    inner_rng = np.random.default_rng(inner_seed)
    val_rel, fit_rel = _stratified_indices(y_train, val_fraction, inner_rng)
    X_fit, y_fit = X_train[fit_rel], y_train[fit_rel]
    X_val, y_val = X_train[val_rel], y_train[val_rel]

    scaler_mean = scaler_std = None
    if standardise:
        # z = (x - mean) / std, with mean/std from the fit rows only.
        scaler_mean = X_fit.mean(axis=0)
        scaler_std = X_fit.std(axis=0)
        scaler_std = np.where(scaler_std == 0.0, 1.0, scaler_std)
        X_fit = (X_fit - scaler_mean) / scaler_std
        X_val = (X_val - scaler_mean) / scaler_std
        X_test = (X_test - scaler_mean) / scaler_std

    return Datasets(
        X_fit=X_fit,
        y_fit=y_fit,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
    )
